"""
Experiment 44: Six-Channel Few-Shot Spatial Adaptation (K = 0, 1, 2, 4 calibration trials).

Protocol (Strict Zero-Leakage Paired Design):
  1. For each LOSO fold `te_sid` (S1..S18), train or load `B_partial_finetune` strictly on the
     other 17 subjects (`fold_{te_sid}_B.pt` saved for future reuse).
  2. Freeze the entire 6-channel backbone (`SixChannelNeuroConformerDecoder`).
  3. Reserve `trials 4..N` (56 trials) as the FIXED untouched test set across all K in {0, 1, 2, 4}
     so every comparison is 100% paired on identical test trials.
  4. Fit `SpatialEEGAdapter(channels=12)` on `trials 0..K-1` only (15 epochs, lr=1e-3, Frobenius
     identity regularization + convex shrinkage).
  5. Report per-subject and 18-subject cohort results (including Sticky Accuracy AND Coverage %).
"""

from __future__ import annotations
import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
import torch
import torch.nn.functional as F
import torch.optim as optim

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import DTU_EEG_ROOT, DTU_AUDIO_ROOT, OUTPUT_ROOT, AUDIO_MAPPING_PATH, TARGET_FS_HZ
from configs.montage_config import TARGET_CHANNELS
from src.data.dtu_raw_loader import discover_dtu_subjects
from src.data.audio_mapping import load_audio_mapping, index_audio_files, resolve_trial_audio_pair
from src.audio.gammatone import precompute_audio_cache_parallel
from src.models.neuro_conformer_6ch import SixChannelNeuroConformerDecoder, load_compatible_weights_from_8ch
from src.models.spatial_adapter import SpatialEEGAdapter
from src.selective_aad.temporal_gate import StickyHysteresisGate
from src.selective_aad.metrics import calculate_selective_metrics, compute_temporal_stability_metrics
from scripts.train_dtu_6ch_experiment43 import (
    FS,
    build_gpu_banks,
    build_window_indices,
    gather_6ch_batch,
    prepare_or_load_dtu_6ch_subject,
    set_trainable_scope,
)


def fit_spatial_adapter_gpu(
    model: SixChannelNeuroConformerDecoder,
    eeg_bank: torch.Tensor,
    audio_bank: torch.Tensor,
    cal_trials: List[Dict],
    device: torch.device,
    epochs: int = 15,
    lr: float = 1e-3,
    l2_identity: float = 0.05,
) -> Tuple[SpatialEEGAdapter, float]:
    """Fits 12-ch SpatialEEGAdapter with Frobenius identity reg and convex shrinkage on GPU."""
    adapter = SpatialEEGAdapter(channels=12).to(device)
    if not cal_trials:
        return adapter, 1.0

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    g_c, a_c, b_c, s_c = build_window_indices(cal_trials, 5 * FS, 1 * FS, device)
    if len(g_c) == 0:
        return adapter, 1.0
    t_off = torch.arange(5 * FS, device=device).unsqueeze(0)
    bx, ba, bb = gather_6ch_batch(eeg_bank, audio_bank, g_c, a_c, b_c, s_c, t_off)
    bx = (bx - bx.mean(dim=-1, keepdim=True)) / (bx.std(dim=-1, keepdim=True) + 1e-8)
    ba = (ba - ba.mean(dim=-1, keepdim=True)) / (ba.std(dim=-1, keepdim=True) + 1e-8)
    bb = (bb - bb.mean(dim=-1, keepdim=True)) / (bb.std(dim=-1, keepdim=True) + 1e-8)

    # Symmetrized dual-target batch
    bx_aug = torch.cat([bx, bx], dim=0)
    c1_aug = torch.cat([ba, bb], dim=0)
    c2_aug = torch.cat([bb, ba], dim=0)
    y_aug = torch.cat([torch.ones(len(bx), device=device), torch.zeros(len(bx), device=device)], dim=0)

    opt = optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-4)
    adapter.train()
    gen = torch.Generator(device=device)
    gen.manual_seed(44)
    for _ in range(epochs):
        perm = torch.randperm(len(bx_aug), generator=gen, device=device)
        for i in range(0, len(bx_aug), 64):
            sel = perm[i:i + 64]
            opt.zero_grad(set_to_none=True)
            d, _, _ = model(adapter(bx_aug[sel]), c1_aug[sel], c2_aug[sel])
            loss = F.binary_cross_entropy_with_logits(d, y_aug[sel]) + l2_identity * adapter.identity_regularization_loss()
            loss.backward()
            opt.step()

    W_tr = adapter.proj.weight.data.clone()
    eye = torch.eye(12, device=device).unsqueeze(-1)
    best_lam, best_acc, best_loss = 0.0, -1.0, float("inf")
    adapter.eval()
    with torch.no_grad():
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            adapter.proj.weight.data.copy_((1.0 - lam) * eye + lam * W_tr)
            d, _, _ = model(adapter(bx_aug), c1_aug, c2_aug)
            loss_v = F.binary_cross_entropy_with_logits(d, y_aug, reduction="sum").item()
            acc_v = float(((d > 0.0) == (y_aug > 0.5)).float().mean().item())
            if acc_v > best_acc or (abs(acc_v - best_acc) < 1e-4 and loss_v < best_loss):
                best_acc, best_loss, best_lam = acc_v, loss_v, lam
    adapter.proj.weight.data.copy_((1.0 - best_lam) * eye + best_lam * W_tr)

    with torch.no_grad():
        cal_d, _, _ = model(adapter(bx_aug), c1_aug, c2_aug)
    cal_std = float(cal_d.std().item()) if len(cal_d) > 1 else 1.0
    return adapter, float(np.clip(cal_std, 0.6, 2.0))


@torch.no_grad()
def eval_adapted_windows(
    model: SixChannelNeuroConformerDecoder,
    adapter: SpatialEEGAdapter,
    eeg_bank: torch.Tensor,
    audio_bank: torch.Tensor,
    trials: List[Dict],
    win_sec: float,
    step_sec: float,
    device: torch.device,
    control_mode: str = "true",
    seed: int = 44,
    return_per_trial: bool = False,
):
    model.eval()
    adapter.eval()
    win_smp, step_smp = int(win_sec * FS), int(step_sec * FS)
    gids, aids, bids, starts = build_window_indices(trials, win_smp, step_smp, device)
    if len(gids) == 0:
        return (50.0, [], []) if return_per_trial else 50.0
    t_off = torch.arange(win_smp, device=device).unsqueeze(0)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    all_m = []
    use_cuda = device.type == "cuda"

    for i in range(0, len(gids), 512):
        sl = slice(i, i + 512)
        bx, ba, bb = gather_6ch_batch(eeg_bank, audio_bank, gids[sl], aids[sl], bids[sl], starts[sl], t_off)
        bx = (bx - bx.mean(dim=-1, keepdim=True)) / (bx.std(dim=-1, keepdim=True) + 1e-8)
        ba = (ba - ba.mean(dim=-1, keepdim=True)) / (ba.std(dim=-1, keepdim=True) + 1e-8)
        bb = (bb - bb.mean(dim=-1, keepdim=True)) / (bb.std(dim=-1, keepdim=True) + 1e-8)
        if control_mode == "zero_eeg":
            bx = torch.zeros_like(bx)
        elif control_mode == "shuffled_eeg_time":
            bx = bx[..., torch.randperm(bx.shape[-1], generator=gen, device=device)]
        bx = adapter(bx)
        with torch.amp.autocast("cuda", enabled=use_cuda):
            d, _, _ = model(bx, ba, bb)
        all_m.append(d.float().cpu().numpy())

    margins_flat = np.concatenate(all_m)
    acc = float(np.mean(np.where(np.abs(margins_flat) < 1e-6, 0.5, (margins_flat > 0.0).astype(float)))) * 100.0
    if not return_per_trial:
        return acc
    per_trial_m, per_trial_l, offset = [], [], 0
    for tr in trials:
        nw = max(0, (tr["min_len"] - win_smp) // step_smp + 1)
        per_trial_m.append(margins_flat[offset:offset + nw])
        per_trial_l.append(np.ones(nw, dtype=np.int64))
        offset += nw
    assert offset == len(margins_flat)
    return acc, per_trial_m, per_trial_l


def train_or_load_b_fold(
    te_sid: str,
    fi: int,
    eeg_bank: torch.Tensor,
    audio_bank: torch.Tensor,
    idx_map: Dict[str, List[Dict]],
    subjects: List[str],
    ckpt_8ch: Path,
    fold_ckpt_dir: Path,
    batch_size: int,
    patience: int,
    smoke_test: bool,
    device: torch.device,
) -> SixChannelNeuroConformerDecoder:
    fold_ckpt = fold_ckpt_dir / f"fold_{te_sid}_B.pt"
    model = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17).to(device)
    if fold_ckpt.exists():
        model.load_state_dict(torch.load(fold_ckpt, map_location=device, weights_only=True))
        return model

    tr_trials, va_trials = [], []
    for s in subjects:
        if s == te_sid:
            continue
        for idx, tr in enumerate(idx_map[s]):
            (va_trials if idx % 10 == 0 else tr_trials).append(tr)

    load_compatible_weights_from_8ch(model, ckpt_8ch)
    g_tr, a_tr, b_tr, s_tr = build_window_indices(tr_trials, 5 * FS, 2 * FS, device)
    g_va, a_va, b_va, s_va = build_window_indices(va_trials, 5 * FS, 2 * FS, device)
    t_off = torch.arange(5 * FS, device=device).unsqueeze(0)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    gen = torch.Generator(device=device)
    gen.manual_seed(44 + fi)

    stages = [("frozen_proj_only", 1 if smoke_test else 4, 3e-4), ("unfreeze_partial", 1 if smoke_test else 8, 8e-5)]
    best_val_acc, best_val_loss, best_w = -1.0, float("inf"), deepcopy(model.state_dict())

    for scope, n_ep, lr in stages:
        set_trainable_scope(model, scope)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = optim.AdamW(params, lr=lr, weight_decay=5e-2)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep), eta_min=1e-5)
        no_imp = 0
        for _ in range(n_ep):
            model.train()
            perm = torch.randperm(len(g_tr), generator=gen, device=device)
            for b0 in range(0, len(g_tr), batch_size):
                sel = perm[b0:b0 + batch_size]
                bx, bya, byb = gather_6ch_batch(eeg_bank, audio_bank, g_tr[sel], a_tr[sel], b_tr[sel], s_tr[sel], t_off)
                swap = torch.rand(bx.size(0), generator=gen, device=device) > 0.5
                c1 = torch.where(swap[:, None, None], byb, bya)
                c2 = torch.where(swap[:, None, None], bya, byb)
                tsign = torch.where(swap, -1.0, 1.0)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    d, _, _ = model(bx, c1, c2)
                    p_c = torch.sigmoid((tsign * d) / 0.5)
                    loss = (torch.clamp(1.0 - p_c, 0.15, 1.0) * 0.5 * F.softplus((0.35 - tsign * d) / 0.5)).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
            sched.step()

            model.eval()
            va_loss, va_corr, tot_va = 0.0, 0, 0
            with torch.no_grad():
                for b0 in range(0, len(g_va), 512):
                    sl = slice(b0, b0 + 512)
                    bx, bya, byb = gather_6ch_batch(eeg_bank, audio_bank, g_va[sl], a_va[sl], b_va[sl], s_va[sl], t_off)
                    with torch.amp.autocast("cuda", enabled=use_cuda):
                        d, _, _ = model(bx, bya, byb)
                        p_c = torch.sigmoid(d / 0.5)
                        v_l = (torch.clamp(1.0 - p_c, 0.15, 1.0) * 0.5 * F.softplus((0.35 - d) / 0.5)).mean()
                    va_loss += v_l.item() * bx.size(0)
                    va_corr += int((d > 0).sum().item())
                    tot_va += bx.size(0)
            v_acc, v_l = (va_corr / max(1, tot_va)) * 100.0, va_loss / max(1, tot_va)
            if (v_acc > best_val_acc) or (abs(v_acc - best_val_acc) < 1e-4 and v_l < best_val_loss):
                best_val_acc, best_val_loss, best_w, no_imp = v_acc, v_l, deepcopy(model.state_dict()), 0
            else:
                no_imp += 1
                if patience > 0 and no_imp >= patience:
                    break

    model.load_state_dict(best_w)
    fold_ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in best_w.items()}, fold_ckpt)
    return model


def eval_subject_across_k(
    model: SixChannelNeuroConformerDecoder,
    te_sid: str,
    fi: int,
    eeg_bank: torch.Tensor,
    audio_bank: torch.Tensor,
    subject_trials: List[Dict],
    k_values: Tuple[int, ...],
    device: torch.device,
) -> Dict[int, Dict]:
    """Evaluates K in {0, 1, 2, 4} on identical fixed test trials (trials 4..N)."""
    max_k = max(k_values)
    assert len(subject_trials) > max_k, f"{te_sid} has too few trials ({len(subject_trials)}) for max_k={max_k}"
    test_trials = subject_trials[max_k:]  # Fixed untouched test set (trials 4..59)
    out = {}

    for k in k_values:
        cal_trials = subject_trials[:k]
        adapter, cal_temp = fit_spatial_adapter_gpu(model, eeg_bank, audio_bank, cal_trials, device)
        t_adapt_5s, margins, labels = eval_adapted_windows(model, adapter, eeg_bank, audio_bank, test_trials, 5.0, 0.5, device, "true", 44 + fi, return_per_trial=True)
        gt_str = np.where(np.concatenate(labels) == 1, "A", "B")

        leaky_trials = []
        for m_seq in margins:
            l_seq, rm = np.zeros_like(m_seq), 0.0
            for idx_w, v in enumerate(m_seq):
                rm = 0.90 * rm + v
                l_seq[idx_w] = rm
            leaky_trials.append(l_seq)
        leaky_5s = calculate_selective_metrics(np.where(np.concatenate(leaky_trials) >= 0, "A", "B"), gt_str)["selective_accuracy"] * 100.0

        t4_decs = []
        for m_seq in margins:
            gate = StickyHysteresisGate(alpha=0.85, threshold_switch=0.20 * cal_temp, threshold_maintain=0.08 * cal_temp, n_confirm=2, temperature=cal_temp)
            t4_decs.append(np.array([gate.update(float(v), is_artifact=False)["decision"] for v in m_seq]))
        m_t4 = calculate_selective_metrics(np.concatenate(t4_decs), gt_str)
        sticky_5s = m_t4["selective_accuracy"] * 100.0 if m_t4["accepted_count"] > 0 else t_adapt_5s
        sticky_cov = m_t4["coverage"] * 100.0
        sticky_fsw = float(np.mean([compute_temporal_stability_metrics(d, np.where(l == 1, "A", "B"), 0.5)["false_switches_per_minute"] for d, l in zip(t4_decs, labels)]))

        acc_10s = eval_adapted_windows(model, adapter, eeg_bank, audio_bank, test_trials, 10.0, 10.0, device, "true", 44 + fi)
        acc_20s = eval_adapted_windows(model, adapter, eeg_bank, audio_bank, test_trials, 20.0, 20.0, device, "true", 44 + fi)
        shuf_5s = eval_adapted_windows(model, adapter, eeg_bank, audio_bank, test_trials, 5.0, 5.0, device, "shuffled_eeg_time", 44 + fi)
        zero_5s = eval_adapted_windows(model, adapter, eeg_bank, audio_bank, test_trials, 5.0, 5.0, device, "zero_eeg", 44 + fi)

        out[k] = {
            "adapted_5s": round(t_adapt_5s, 2),
            "leaky_5s": round(leaky_5s, 2),
            "sticky_5s": round(sticky_5s, 2),
            "sticky_coverage_pct": round(sticky_cov, 2),
            "sticky_fsw_per_min": round(sticky_fsw, 2),
            "acc_10s": round(acc_10s, 2),
            "acc_20s": round(acc_20s, 2),
            "ctrl_shuf_eeg": round(shuf_5s, 2),
            "ctrl_zero_eeg": round(zero_5s, 2),
            "n_test_trials": len(test_trials),
        }
    return out


def _gpu_worker_exp44(
    gpu_id: int,
    task_items: List[Tuple[int, str]],
    preproc_dir: Path,
    audio_cache_dir: Path,
    ckpt_8ch: Path,
    fold_ckpt_dir: Path,
    k_values: Tuple[int, ...],
    batch_size: int,
    patience: int,
    smoke_test: bool,
) -> List[Tuple[str, Dict[int, Dict]]]:
    dev = torch.device(f"cuda:{gpu_id}") if torch.cuda.is_available() else torch.device("cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True

    audio_dict = {p.name.replace("_17ch.npy", ".wav").lower(): np.load(p) for p in sorted(audio_cache_dir.glob("*_17ch.npy"))}
    subj_trials = {}
    for cp in sorted(preproc_dir.glob("*_6ch_db.npz"), key=lambda x: int(x.stem.split("_")[0][1:])):
        sid = cp.stem.split("_")[0].upper()
        npz = np.load(cp, allow_pickle=True)
        meta = json.loads(str(npz["meta_json"]))
        subj_trials[sid] = [{"trial_index": m["trial_index"], "eeg": npz[f"eeg_{i}"], "fa": m["fa"], "fb": m["fb"], "min_len": m["min_len"]} for i, m in enumerate(meta)]

    eb, ab, idx_map = build_gpu_banks(subj_trials, audio_dict, dev)
    del subj_trials, audio_dict
    gc.collect()
    subjects = sorted(idx_map.keys(), key=lambda s: int(s[1:]))
    results = []
    for fi, te_sid in task_items:
        tf0 = time.time()
        model = train_or_load_b_fold(te_sid, fi, eb, ab, idx_map, subjects, ckpt_8ch, fold_ckpt_dir, batch_size, patience, smoke_test, dev)
        res_k = eval_subject_across_k(model, te_sid, fi, eb, ab, idx_map[te_sid], k_values, dev)
        dt = time.time() - tf0
        print(
            f"  [EXP44 GPU{gpu_id}] {te_sid:3s} ({dt:4.1f}s) | "
            + " | ".join([f"K={k}: Sticky={res_k[k]['sticky_5s']:5.1f}% (cov={res_k[k]['sticky_coverage_pct']:4.1f}%), Leaky={res_k[k]['leaky_5s']:5.1f}%" for k in k_values]),
            flush=True,
        )
        results.append((te_sid, res_k))
    return results


def main():
    parser = argparse.ArgumentParser(description="Experiment 44: 6-Ch Few-Shot SpatialEEGAdapter (K=0,1,2,4)")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--checkpoint-8ch", type=Path, default=REPO_ROOT / "checkpoints" / "hybrid_neuro_conformer_seed44.pt")
    parser.add_argument("--k-values", type=int, nargs="+", default=[0, 1, 2, 4])
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    out_dir = args.output_root / ("experiment44_fewshot_smoke" if args.smoke_test else "experiment44_fewshot")
    out_dir.mkdir(parents=True, exist_ok=True)
    fold_ckpt_dir = out_dir / "fold_checkpoints_B"
    audio_cache_dir = args.output_root / "gammatone_17ch_cache"
    preproc_dir = args.output_root / "dtu_6ch_preproc_cache"

    eeg_files = discover_dtu_subjects(args.eeg_root)
    mapping = load_audio_mapping(args.mapping_path)
    audio_idx = index_audio_files(args.audio_root)
    needed_wavs = sorted({p for mp in eeg_files for t in range(60) for p in resolve_trial_audio_pair(mapping, audio_idx, mp.stem.upper(), t)[:2] if p is not None}, key=lambda x: x.name.lower())
    gammatone_cache = precompute_audio_cache_parallel(needed_wavs, audio_cache_dir, mode="17ch", audio_lowpass_hz=8.0, target_fs=int(TARGET_FS_HZ), n_jobs=-1)
    audio_lens = {k: v.shape[1] for k, v in gammatone_cache.items()}
    del gammatone_cache
    gc.collect()

    all_sids = [sid for sid, _ in Parallel(n_jobs=min(4, os.cpu_count() or 2), prefer="threads")(delayed(prepare_or_load_dtu_6ch_subject)(mp, mapping, audio_idx, audio_lens, preproc_dir) for mp in eeg_files)]
    subjects = sorted(all_sids, key=lambda s: int(s[1:]))
    eval_subjects = ["S1"] if args.smoke_test else subjects
    tasks = list(enumerate(eval_subjects))
    n_workers = min(max(1, n_gpus), len(tasks))
    k_tuple = tuple(sorted(args.k_values))

    if n_workers <= 1:
        nested = [_gpu_worker_exp44(0, tasks, preproc_dir, audio_cache_dir, args.checkpoint_8ch, fold_ckpt_dir, k_tuple, args.batch_size, args.patience, args.smoke_test)]
    else:
        shards = [tasks[i::n_workers] for i in range(n_workers)]
        with mp.get_context("spawn").Pool(processes=n_workers) as pool:
            nested = pool.starmap(_gpu_worker_exp44, [(g, shards[g], preproc_dir, audio_cache_dir, args.checkpoint_8ch, fold_ckpt_dir, k_tuple, args.batch_size, args.patience, args.smoke_test) for g in range(n_workers)])

    per_subject = {sid: rk for sub_list in nested for sid, rk in sub_list}
    summary_k, paired_stats = {}, {}
    for k in k_tuple:
        rows = {sid: per_subject[sid][k] for sid in eval_subjects}
        pd.DataFrame.from_dict(rows, orient="index").to_csv(out_dir / f"fewshot_K{k}_per_subject.csv")
        summary_k[str(k)] = {m: round(float(np.mean([rows[sid][m] for sid in eval_subjects])), 2) for m in next(iter(rows.values())).keys()}
        if k > 0 and 0 in k_tuple and len(eval_subjects) > 1:
            for metric in ("adapted_5s", "leaky_5s", "sticky_5s", "acc_20s"):
                ak = np.array([per_subject[s][k][metric] for s in eval_subjects])
                a0 = np.array([per_subject[s][0][metric] for s in eval_subjects])
                t_s, p_t = stats.ttest_rel(ak, a0)
                paired_stats[f"K{k}_vs_K0_{metric}"] = {"mean_delta_pp": round(float(np.mean(ak - a0)), 2), "paired_p": float(p_t)}

    (out_dir / "experiment44_summary.json").write_text(json.dumps({"total_sec": round(time.time() - t0, 1), "summary_by_k": summary_k, "paired_vs_K0": paired_stats, "per_subject": per_subject}, indent=2), encoding="utf-8")
    print(f"\n=== EXPERIMENT 44 SUMMARY ({time.time() - t0:.1f}s) ===")
    for k in k_tuple:
        m = summary_k[str(k)]
        print(f"  K={k}: Adapt5s={m['adapted_5s']:5.2f}% | Leaky5s={m['leaky_5s']:5.2f}% | Sticky5s={m['sticky_5s']:5.2f}% (cov={m['sticky_coverage_pct']:5.2f}%, fsw={m['sticky_fsw_per_min']:.2f}/m) | 10s={m['acc_10s']:5.2f}% | 20s={m['acc_20s']:5.2f}% | Shuf={m['ctrl_shuf_eeg']:5.2f}% | Zero={m['ctrl_zero_eeg']:5.2f}%")


if __name__ == "__main__":
    main()
