"""
Experiment 43: Train and Validate SixChannelNeuroConformerDecoder on Public DTU (18-Fold LOSO).

Compares three controlled configurations on identical subject-independent LOSO folds:
  A. transfer_frozen:  Load 178/179 tensors from hybrid_neuro_conformer_seed44.pt; freeze transferred layers; train only 6-ch eeg_encoder.proj.
  B. partial_finetune: Stage 1 frozen proj warmup (4 ep) -> Stage 2 unfreeze eeg_encoder.conformer, sinc_net, classifier_head (8 ep).
  C. scratch:          Train SixChannelNeuroConformerDecoder from scratch (12 ep) with no transferred weights.

Reports:
  - Accuracy (5s Tier 1, 5s Leaky, 5s Sticky Hysteresis, 10s, 20s)
  - Per-class Precision/Recall, Macro-F1, Weighted-F1, Confusion Matrix, False switches/min
  - Training/validation curves
  - 4 Negative Controls (zero_eeg, shuffled_eeg_time, shuffled_labels, swap_ab)
  - Exports best 6-channel checkpoint (selected strictly by validation accuracy) compatible with run_hardware_inference.py.
"""

from __future__ import annotations
import argparse
import gc
import json
import os
import random
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import DTU_EEG_ROOT, DTU_AUDIO_ROOT, OUTPUT_ROOT, AUDIO_MAPPING_PATH, TARGET_FS_HZ
from configs.montage_config import TARGET_CHANNELS, resolve_channel_indices
from src.data.dtu_raw_loader import discover_dtu_subjects, load_raw_dtu_subject
from src.data.audio_mapping import load_audio_mapping, index_audio_files, resolve_trial_audio_pair
from src.audio.gammatone import precompute_audio_cache_parallel
from src.preprocessing.causal_eeg import CausalEEGPreprocessor
from src.streaming.causal_filters import DualBandCausalEEGFilter
from src.models.neuro_conformer_6ch import SixChannelNeuroConformerDecoder, load_compatible_weights_from_8ch
from src.selective_aad.temporal_gate import SignalQualityMonitor, StickyHysteresisGate
from src.selective_aad.metrics import calculate_selective_metrics, compute_temporal_stability_metrics
from src.training.neuroconformer_pipeline import FS, evaluate_streaming_trials, evaluate_windows


def prepare_dtu_6ch_subject(mp: Path, mapping: Dict, audio_idx: Dict[str, Path], gammatone_cache: Dict[str, np.ndarray]) -> Tuple[str, List[Dict]]:
    raw = load_raw_dtu_subject(mp)
    scalp_names = [raw.channel_names[i] for i in raw.scalp_indices]
    ch_idx = resolve_channel_indices(scalp_names, TARGET_CHANNELS)  # [FT7, T7, TP7, FT8, T8, TP8]
    eeg64 = CausalEEGPreprocessor().preprocess_continuous_to_64hz(
        raw.eeg_scalp, raw.veog, raw.heog, use_car=True, use_eog=True, zero_phase=True
    )
    del raw.eeg_scalp, raw.veog, raw.heog
    gc.collect()

    flt = DualBandCausalEEGFilter(1.0, 6.5, 8.0, 13.0, fs=float(TARGET_FS_HZ), order=2, n_channels=6)
    trials_out = []
    for tr in raw.trials:
        pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, raw.subject_id, tr.trial_index)
        if pa is None or pb is None:
            continue
        fa, fb = pa.name.lower(), pb.name.lower()
        if fa not in gammatone_cache or fb not in gammatone_cache:
            continue
        s0, s1 = tr.start_sample // 8, tr.end_sample // 8
        raw_eeg = eeg64[s0:s1, ch_idx].astype(np.float32)
        ya_c = gammatone_cache[fa].astype(np.float32)  # (17, T)
        yb_c = gammatone_cache[fb].astype(np.float32)
        ml = min(len(raw_eeg), ya_c.shape[-1], yb_c.shape[-1])
        if ml < 5 * FS:
            continue
        flt.reset()
        erp, alpha = flt.process_chunk(raw_eeg[:ml])
        erp = (erp - erp.mean(axis=0, keepdims=True)) / (erp.std(axis=0, keepdims=True) + 1e-12)
        alpha = (alpha - alpha.mean(axis=0, keepdims=True)) / (alpha.std(axis=0, keepdims=True) + 1e-12)
        trials_out.append({
            "trial_index": tr.trial_index,
            "eeg": np.concatenate([erp, alpha], axis=-1).astype(np.float32),  # (T, 12)
            "ya": ya_c[:, :ml],
            "yb": yb_c[:, :ml],
            "min_len": ml,
        })
    del eeg64
    gc.collect()
    return raw.subject_id, trials_out


def chunk_trials_6ch(trials: List[Dict], win_smp: int = 320, hop_smp: int = 64):
    X, YA, YB = [], [], []
    for tr in trials:
        x_t = tr["eeg"].T
        s = 0
        while s + win_smp <= tr["min_len"]:
            e = s + win_smp
            X.append(x_t[:, s:e])
            YA.append(tr["ya"][:, s:e])
            YB.append(tr["yb"][:, s:e])
            s += hop_smp
    return np.stack(X), np.stack(YA), np.stack(YB)


def set_trainable_scope(model: SixChannelNeuroConformerDecoder, mode: str):
    """Configures which parameters are trainable for Configs A, B, and C."""
    if mode == "scratch" or mode == "unfreeze_partial":
        for p in model.parameters():
            p.requires_grad = (mode == "scratch")
        if mode == "unfreeze_partial":
            for p in model.model.eeg_encoder.parameters():
                p.requires_grad = True
            for p in model.model.classifier_head.parameters():
                p.requires_grad = True
    elif mode == "frozen_proj_only":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.model.eeg_encoder.proj.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Unknown scope mode: {mode}")


def eval_shuffled_labels_5s(model, te_eeg, te_ya, te_yb, device, seed: int = 44) -> float:
    rng = np.random.default_rng(seed + 123)
    if len(te_ya) < 2:
        return 50.0
    perm = rng.permutation(len(te_ya))
    while np.any(perm == np.arange(len(te_ya))):
        perm = rng.permutation(len(te_ya))
    acc, _ = evaluate_windows(model, te_eeg, [te_ya[i] for i in perm], [te_yb[i] for i in perm], 5 * FS, device, control_mode="true")
    return acc


def train_fold(
    cfg_name: str,
    tr_trials: List[Dict],
    va_trials: List[Dict],
    te_trials: List[Dict],
    ckpt_8ch: Path,
    batch_size: int,
    device: torch.device,
    seed: int = 44,
) -> Tuple[Dict, Dict, List[Dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    X_tr, YA_tr, YB_tr = chunk_trials_6ch(tr_trials, 5 * FS, 1 * FS)
    X_va, YA_va, YB_va = chunk_trials_6ch(va_trials, 5 * FS, 1 * FS)
    use_cuda = device.type == "cuda"
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(YA_tr).float(), torch.from_numpy(YB_tr).float()),
                           batch_size=batch_size, shuffle=True, num_workers=2 if use_cuda else 0, pin_memory=use_cuda)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va).float(), torch.from_numpy(YA_va).float(), torch.from_numpy(YB_va).float()),
                           batch_size=batch_size, shuffle=False, num_workers=2 if use_cuda else 0, pin_memory=use_cuda)

    model = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17).to(device)
    if cfg_name in ("A_transfer_frozen", "B_partial_finetune"):
        load_compatible_weights_from_8ch(model, ckpt_8ch)

    if cfg_name == "A_transfer_frozen":
        stages = [("frozen_proj_only", 12, 3e-4)]
    elif cfg_name == "B_partial_finetune":
        stages = [("frozen_proj_only", 4, 3e-4), ("unfreeze_partial", 8, 8e-5)]
    else:
        stages = [("scratch", 12, 1.2e-4)]

    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    best_val_acc, best_val_loss, best_weights = -1.0, float("inf"), deepcopy(model.state_dict())
    history = []
    global_ep = 0

    for scope, n_ep, lr in stages:
        set_trainable_scope(model, scope)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = optim.AdamW(params, lr=lr, weight_decay=5e-2)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep), eta_min=1e-5)

        for _ in range(n_ep):
            global_ep += 1
            model.train()
            tr_loss, tr_corr, n_tr = 0.0, 0, 0
            for bx, bya, byb in tr_loader:
                bx, bya, byb = bx.to(device, non_blocking=True), bya.to(device, non_blocking=True), byb.to(device, non_blocking=True)
                swap = torch.rand(bx.size(0), device=device) > 0.5
                c1 = torch.where(swap[:, None, None], byb, bya)
                c2 = torch.where(swap[:, None, None], bya, byb)
                tsign = torch.where(swap, -1.0, 1.0)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    delta, _, _ = model(bx, c1, c2)
                    p_corr = torch.sigmoid((tsign * delta) / 0.5)
                    loss = (torch.clamp(1.0 - p_corr, 0.15, 1.0) * 0.5 * F.softplus((0.35 - tsign * delta) / 0.5)).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                tr_loss += loss.item() * bx.size(0)
                tr_corr += int(((tsign * delta) > 0).sum().item())
                n_tr += bx.size(0)
            sched.step()

            model.eval()
            va_loss, va_corr, n_va = 0.0, 0, 0
            with torch.no_grad():
                for bx, bya, byb in va_loader:
                    bx, bya, byb = bx.to(device, non_blocking=True), bya.to(device, non_blocking=True), byb.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_cuda):
                        delta, _, _ = model(bx, bya, byb)
                        p_corr = torch.sigmoid(delta / 0.5)
                        v_loss = (torch.clamp(1.0 - p_corr, 0.15, 1.0) * 0.5 * F.softplus((0.35 - delta) / 0.5)).mean()
                    va_loss += v_loss.item() * bx.size(0)
                    va_corr += int((delta > 0).sum().item())
                    n_va += bx.size(0)
            v_acc = (va_corr / max(1, n_va)) * 100.0
            v_l = va_loss / max(1, n_va)
            history.append({"epoch": global_ep, "scope": scope, "train_loss": tr_loss / max(1, n_tr), "train_acc": tr_corr / max(1, n_tr) * 100.0, "val_loss": v_l, "val_acc": v_acc})
            if (v_acc > best_val_acc) or (abs(v_acc - best_val_acc) < 1e-4 and v_l < best_val_loss):
                best_val_acc, best_val_loss, best_weights = v_acc, v_l, deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    model.eval()
    te_eeg = [t["eeg"] for t in te_trials]
    te_ya = [t["ya"] for t in te_trials]
    te_yb = [t["yb"] for t in te_trials]

    margins, labels, raw_eeg = evaluate_streaming_trials(model, None, te_eeg, te_ya, te_yb, window_sec=5.0, step_sec=0.5, fs=FS, device=device)
    flat_m = np.concatenate(margins)
    flat_l = np.concatenate(labels)
    gt_str = np.where(flat_l == 1, "A", "B")
    t1_acc = calculate_selective_metrics(np.where(flat_m >= 0, "A", "B"), gt_str)["selective_accuracy"] * 100.0

    leaky_trials = []
    for m_seq in margins:
        l_seq, rm = np.zeros_like(m_seq), 0.0
        for k, v in enumerate(m_seq):
            rm = 0.90 * rm + v
            l_seq[k] = rm
        leaky_trials.append(l_seq)
    leaky_acc = calculate_selective_metrics(np.where(np.concatenate(leaky_trials) >= 0, "A", "B"), gt_str)["selective_accuracy"] * 100.0

    sq_mon = SignalQualityMonitor()
    t4_decs = []
    for m_seq, eeg_tr in zip(margins, raw_eeg):
        gate = StickyHysteresisGate(alpha=0.85, threshold_switch=0.20, threshold_maintain=0.08, n_confirm=2)
        decs = [gate.update(v, is_artifact=not sq_mon.check_eeg_window(w)["is_valid"])["decision"] for v, w in zip(m_seq, eeg_tr)]
        t4_decs.append(np.array(decs))
    m_t4 = calculate_selective_metrics(np.concatenate(t4_decs), gt_str)
    t4_acc = m_t4["selective_accuracy"] * 100.0 if m_t4["accepted_count"] > 0 else t1_acc
    t4_fsw = float(np.mean([compute_temporal_stability_metrics(d, np.where(l == 1, "A", "B"), 0.5)["false_switches_per_minute"] for d, l in zip(t4_decs, labels)]))

    y_true_sym = np.concatenate([np.ones(len(flat_m), dtype=int), np.zeros(len(flat_m), dtype=int)])
    y_pred_sym = np.concatenate([(flat_m >= 0).astype(int), (-flat_m >= 0).astype(int)])
    prec_c, rec_c, _, _ = precision_recall_fscore_support(y_true_sym, y_pred_sym, labels=[0, 1], average=None, zero_division=0)
    _, _, f1_mac, _ = precision_recall_fscore_support(y_true_sym, y_pred_sym, average="macro", zero_division=0)
    _, _, f1_wt, _ = precision_recall_fscore_support(y_true_sym, y_pred_sym, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true_sym, y_pred_sym, labels=[0, 1]).tolist()

    acc_10s, _ = evaluate_windows(model, te_eeg, te_ya, te_yb, 10 * FS, device, control_mode="true")
    acc_20s, _ = evaluate_windows(model, te_eeg, te_ya, te_yb, 20 * FS, device, control_mode="true")
    ctrl_zero, _ = evaluate_windows(model, te_eeg, te_ya, te_yb, 5 * FS, device, control_mode="zero_eeg")
    ctrl_shuf, _ = evaluate_windows(model, te_eeg, te_ya, te_yb, 5 * FS, device, control_mode="shuffled_eeg_time")
    ctrl_swap, _ = evaluate_windows(model, te_eeg, te_ya, te_yb, 5 * FS, device, control_mode="swap_ab")
    ctrl_shuf_lab = eval_shuffled_labels_5s(model, te_eeg, te_ya, te_yb, device, seed=seed)

    res = {
        "best_val_acc": round(best_val_acc, 2),
        "tier1_5s": round(t1_acc, 2),
        "leaky_5s": round(leaky_acc, 2),
        "sticky_5s": round(t4_acc, 2),
        "sticky_fsw_per_min": round(t4_fsw, 2),
        "acc_10s": round(acc_10s, 2),
        "acc_20s": round(acc_20s, 2),
        "prec_class0": round(float(prec_c[0]) * 100, 2),
        "prec_class1": round(float(prec_c[1]) * 100, 2),
        "rec_class0": round(float(rec_c[0]) * 100, 2),
        "rec_class1": round(float(rec_c[1]) * 100, 2),
        "macro_f1": round(float(f1_mac) * 100, 2),
        "weighted_f1": round(float(f1_wt) * 100, 2),
        "confusion_matrix": cm,
        "ctrl_zero_eeg": round(ctrl_zero, 2),
        "ctrl_shuf_eeg": round(ctrl_shuf, 2),
        "ctrl_shuf_labels": round(ctrl_shuf_lab, 2),
        "ctrl_swap_ab": round(ctrl_swap, 2),
    }
    return res, best_weights, history


def main():
    parser = argparse.ArgumentParser(description="Experiment 43: DTU 6-Ch NeuroConformer LOSO (Transfer vs Partial FT vs Scratch)")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--checkpoint-8ch", type=Path, default=REPO_ROOT / "checkpoints" / "hybrid_neuro_conformer_seed44.pt")
    parser.add_argument("--configs", type=str, nargs="+", default=["A_transfer_frozen", "B_partial_finetune", "C_scratch"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--subjects", type=str, nargs="+", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.output_root / "experiment43_6ch_dtu"
    out_dir.mkdir(parents=True, exist_ok=True)

    eeg_files = discover_dtu_subjects(args.eeg_root)
    mapping = load_audio_mapping(args.mapping_path)
    audio_idx = index_audio_files(args.audio_root)
    needed_wavs = sorted({
        p for mp in eeg_files for t in range(60)
        for p in resolve_trial_audio_pair(mapping, audio_idx, mp.stem.upper(), t)[:2] if p is not None
    }, key=lambda x: x.name.lower())
    gammatone_cache = precompute_audio_cache_parallel(needed_wavs, args.output_root / "gammatone_17ch_cache", mode="17ch", audio_lowpass_hz=8.0, target_fs=int(TARGET_FS_HZ), n_jobs=min(4, os.cpu_count() or 2))

    print(f"[PREPROC] Preprocessing {len(eeg_files)} DTU subjects for TARGET_CHANNELS={TARGET_CHANNELS}...")
    subj_trials: Dict[str, List[Dict]] = {}
    for sid, tlist in Parallel(n_jobs=min(4, os.cpu_count() or 2), prefer="threads")(
        delayed(prepare_dtu_6ch_subject)(mp, mapping, audio_idx, gammatone_cache) for mp in eeg_files
    ):
        subj_trials[sid] = tlist

    subjects = sorted(subj_trials.keys(), key=lambda s: int(s[1:]))
    eval_subjects = [s for s in subjects if not args.subjects or s in {x.upper() for x in args.subjects}]
    all_summary = {}
    best_overall_val, best_overall_cfg, best_overall_weights = -1.0, None, None

    for cfg_name in args.configs:
        print(f"\n=== EXPERIMENT 43: {cfg_name} ({len(eval_subjects)} LOSO folds) ===")
        cfg_res, cfg_hist = {}, {}
        for fi, te_sid in enumerate(eval_subjects):
            tr_trials, va_trials = [], []
            for s in subjects:
                if s == te_sid:
                    continue
                for idx, tr in enumerate(subj_trials[s]):
                    (va_trials if idx % 10 == 0 else tr_trials).append(tr)
            res, weights, hist = train_fold(cfg_name, tr_trials, va_trials, subj_trials[te_sid], args.checkpoint_8ch, args.batch_size, device, seed=44 + fi)
            cfg_res[te_sid] = res
            cfg_hist[te_sid] = hist
            print(f"  [{cfg_name}] {te_sid:3s}: Val={res['best_val_acc']:5.1f}% | T1={res['tier1_5s']:5.1f}% | Leaky={res['leaky_5s']:5.1f}% | Sticky={res['sticky_5s']:5.1f}% ({res['sticky_fsw_per_min']:.2f}/m) | 10s={res['acc_10s']:5.1f}% | 20s={res['acc_20s']:5.1f}% | ShufEEG={res['ctrl_shuf_eeg']:5.1f}% | Zero={res['ctrl_zero_eeg']:5.1f}%")

        scalar_keys = [k for k, v in next(iter(cfg_res.values())).items() if not isinstance(v, list)]
        means = {k: round(float(np.mean([v[k] for v in cfg_res.values()])), 2) for k in scalar_keys}
        total_cm = np.sum([np.array(v["confusion_matrix"]) for v in cfg_res.values()], axis=0).tolist()
        all_summary[cfg_name] = {"means": means, "confusion_matrix_total": total_cm, "per_subject": cfg_res}
        pd.DataFrame.from_dict(cfg_res, orient="index").to_csv(out_dir / f"{cfg_name}_per_subject.csv")
        (out_dir / f"{cfg_name}_curves.json").write_text(json.dumps(cfg_hist, indent=2), encoding="utf-8")
        if means["best_val_acc"] > best_overall_val:
            best_overall_val, best_overall_cfg, best_overall_weights = means["best_val_acc"], cfg_name, weights

    if best_overall_weights is not None:
        torch.save(best_overall_weights, out_dir / "best_6ch_neuroconformer.pt")
    (out_dir / "experiment43_summary.json").write_text(json.dumps({"best_config_by_val": best_overall_cfg, "configs": all_summary}, indent=2), encoding="utf-8")
    print("\n=== EXPERIMENT 43 FINAL COMPARISON ===")
    for c, st in all_summary.items():
        m = st["means"]
        print(f"  {c:20s}: Val={m['best_val_acc']:5.2f}% | T1={m['tier1_5s']:5.2f}% | Leaky={m['leaky_5s']:5.2f}% | Sticky={m['sticky_5s']:5.2f}% | 10s={m['acc_10s']:5.2f}% | 20s={m['acc_20s']:5.2f}% | MacroF1={m['macro_f1']:5.2f}%")


if __name__ == "__main__":
    main()
