"""
Experiment 43: Train and Validate SixChannelNeuroConformerDecoder on Public DTU (18-Fold LOSO).

Maximized Kaggle GPU + CPU Architecture:
  1. Parallel CPU preprocessing + disk cache (`dtu_6ch_preproc_cache/`) + 17-ch Gammatone cache.
  2. Zero-copy GPU-resident trial banks (~165 MB EEG + ~27 MB Audio in VRAM) — zero DataLoader/PCIe bottleneck.
  3. Multi-GPU fold parallelism across T4 x2 (`cuda:0` and `cuda:1` concurrently) when available.
  4. Batched GPU window evaluation for all metrics and 4 negative controls + FP16 AMP.
  5. `--smoke-test` mode runs S1 (2 epochs per config) end-to-end in <1 min before the full 54-fold run.
"""

from __future__ import annotations
import argparse
import gc
import json
import multiprocessing as mp
import os
import random
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import torch
import torch.nn.functional as F
import torch.optim as optim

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

FS = 64


def prepare_or_load_dtu_6ch_subject(
    mp: Path,
    mapping: Dict,
    audio_idx: Dict[str, Path],
    audio_lens: Dict[str, int],
    cache_dir: Path,
) -> Tuple[str, List[Dict]]:
    sid = mp.stem.upper()
    cache_path = cache_dir / f"{sid}_6ch_db.npz"
    if cache_path.exists():
        npz = np.load(cache_path, allow_pickle=True)
        meta = json.loads(str(npz["meta_json"]))
        trials_out = [
            {"trial_index": m["trial_index"], "eeg": npz[f"eeg_{i}"], "fa": m["fa"], "fb": m["fb"], "min_len": m["min_len"]}
            for i, m in enumerate(meta)
        ]
        return sid, trials_out

    raw = load_raw_dtu_subject(mp)
    scalp_names = [raw.channel_names[i] for i in raw.scalp_indices]
    ch_idx = resolve_channel_indices(scalp_names, TARGET_CHANNELS)  # [FT7, T7, TP7, FT8, T8, TP8]
    eeg64 = CausalEEGPreprocessor().preprocess_continuous_to_64hz(
        raw.eeg_scalp, raw.veog, raw.heog, use_car=True, use_eog=True, zero_phase=True
    )
    del raw.eeg_scalp, raw.veog, raw.heog
    gc.collect()

    flt = DualBandCausalEEGFilter(1.0, 6.5, 8.0, 13.0, fs=float(TARGET_FS_HZ), order=2, n_channels=6)
    trials_out, save_dict, meta = [], {}, []
    for tr in raw.trials:
        pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, raw.subject_id, tr.trial_index)
        if pa is None or pb is None:
            continue
        fa, fb = pa.name.lower(), pb.name.lower()
        if fa not in audio_lens or fb not in audio_lens:
            continue
        s0, s1 = tr.start_sample // 8, tr.end_sample // 8
        raw_eeg = eeg64[s0:s1, ch_idx].astype(np.float32)
        ml = min(len(raw_eeg), audio_lens[fa], audio_lens[fb])
        if ml < 5 * FS:
            continue
        flt.reset()
        erp, alpha = flt.process_chunk(raw_eeg[:ml])
        erp = (erp - erp.mean(axis=0, keepdims=True)) / (erp.std(axis=0, keepdims=True) + 1e-12)
        alpha = (alpha - alpha.mean(axis=0, keepdims=True)) / (alpha.std(axis=0, keepdims=True) + 1e-12)
        e_12 = np.concatenate([erp, alpha], axis=-1).astype(np.float32)
        idx_i = len(trials_out)
        save_dict[f"eeg_{idx_i}"] = e_12
        meta.append({"trial_index": tr.trial_index, "fa": fa, "fb": fb, "min_len": ml})
        trials_out.append({"trial_index": tr.trial_index, "eeg": e_12, "fa": fa, "fb": fb, "min_len": ml})

    cache_dir.mkdir(parents=True, exist_ok=True)
    save_dict["meta_json"] = np.array(json.dumps(meta))
    np.savez(cache_path, **save_dict)
    del eeg64
    gc.collect()
    return raw.subject_id, trials_out


def build_gpu_banks(
    subj_trials: Dict[str, List[Dict]],
    audio_dict: Dict[str, np.ndarray],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, List[Dict]]]:
    """Packs 18 subjects' 12-ch EEG and 124 unique 17-ch audio arrays into contiguous GPU banks (~192 MB VRAM)."""
    wav_names = sorted(audio_dict.keys())
    wav_to_id = {n: i for i, n in enumerate(wav_names)}
    max_a = max(a.shape[1] for a in audio_dict.values())
    a_np = np.zeros((len(wav_names), max_a, 17), dtype=np.float32)
    for i, n in enumerate(wav_names):
        arr = audio_dict[n]
        a_np[i, :arr.shape[1], :] = arr.T
    audio_bank = torch.from_numpy(a_np).to(device)

    subjects = sorted(subj_trials.keys(), key=lambda s: int(s[1:]))
    flat_tr = [tr for s in subjects for tr in subj_trials[s]]
    max_e = max(tr["min_len"] for tr in flat_tr)
    e_np = np.zeros((len(flat_tr), max_e, 12), dtype=np.float32)
    indexed: Dict[str, List[Dict]] = {s: [] for s in subjects}
    gid = 0
    for s in subjects:
        for tr in subj_trials[s]:
            L = tr["min_len"]
            e_np[gid, :L, :] = tr["eeg"][:L]
            indexed[s].append({"gid": gid, "aid": wav_to_id[tr["fa"]], "bid": wav_to_id[tr["fb"]], "min_len": L})
            gid += 1
    eeg_bank = torch.from_numpy(e_np).to(device)
    return eeg_bank, audio_bank, indexed


def build_window_indices(trials: List[Dict], win_smp: int, hop_smp: int, device: torch.device):
    gids, aids, bids, starts = [], [], [], []
    for tr in trials:
        s = 0
        while s + win_smp <= tr["min_len"]:
            gids.append(tr["gid"])
            aids.append(tr["aid"])
            bids.append(tr["bid"])
            starts.append(s)
            s += hop_smp
    return (
        torch.tensor(gids, dtype=torch.long, device=device),
        torch.tensor(aids, dtype=torch.long, device=device),
        torch.tensor(bids, dtype=torch.long, device=device),
        torch.tensor(starts, dtype=torch.long, device=device),
    )


def gather_6ch_batch(eeg_bank, audio_bank, gids, aids, bids, starts, t_off):
    t_idx = starts.unsqueeze(1) + t_off  # (B, W)
    bx = eeg_bank[gids.unsqueeze(1), t_idx].transpose(1, 2).contiguous()   # (B, 12, W)
    ba = audio_bank[aids.unsqueeze(1), t_idx].transpose(1, 2).contiguous() # (B, 17, W)
    bb = audio_bank[bids.unsqueeze(1), t_idx].transpose(1, 2).contiguous() # (B, 17, W)
    return bx, ba, bb


def set_trainable_scope(model: SixChannelNeuroConformerDecoder, mode: str):
    if mode in ("scratch", "unfreeze_partial"):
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


@torch.no_grad()
def eval_batched_windows(
    model: SixChannelNeuroConformerDecoder,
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
    win_smp, step_smp = int(win_sec * FS), int(step_sec * FS)
    eval_tr = trials
    if control_mode == "shuffled_labels" and len(trials) > 1:
        rng = np.random.default_rng(seed + 123)
        perm = rng.permutation(len(trials))
        while np.any(perm == np.arange(len(trials))):
            perm = rng.permutation(len(trials))
        eval_tr = [
            {"gid": tr["gid"], "aid": trials[int(perm[i])]["aid"], "bid": trials[int(perm[i])]["bid"],
             "min_len": min(tr["min_len"], trials[int(perm[i])]["min_len"])}
            for i, tr in enumerate(trials)
        ]

    gids, aids, bids, starts = build_window_indices(eval_tr, win_smp, step_smp, device)
    if len(gids) == 0:
        return (50.0, [], [], []) if return_per_trial else 50.0

    t_off = torch.arange(win_smp, device=device).unsqueeze(0)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    all_margins = []
    use_cuda = device.type == "cuda"

    for i in range(0, len(gids), 512):
        sl = slice(i, i + 512)
        bx, ba, bb = gather_6ch_batch(eeg_bank, audio_bank, gids[sl], aids[sl], bids[sl], starts[sl], t_off)
        # Per-window standardization matching original pipeline
        bx = (bx - bx.mean(dim=-1, keepdim=True)) / (bx.std(dim=-1, keepdim=True) + 1e-8)
        ba = (ba - ba.mean(dim=-1, keepdim=True)) / (ba.std(dim=-1, keepdim=True) + 1e-8)
        bb = (bb - bb.mean(dim=-1, keepdim=True)) / (bb.std(dim=-1, keepdim=True) + 1e-8)

        if control_mode == "zero_eeg":
            bx = torch.zeros_like(bx)
        elif control_mode == "shuffled_eeg_time":
            bx = bx[..., torch.randperm(bx.shape[-1], generator=gen, device=device)]
        elif control_mode == "swap_ab":
            ba, bb = bb, ba

        with torch.amp.autocast("cuda", enabled=use_cuda):
            d, _, _ = model(bx, ba, bb)
        all_margins.append(d.float().cpu().numpy())

    margins_flat = np.concatenate(all_margins)
    acc = float(np.mean(np.where(np.abs(margins_flat) < 1e-6, 0.5, (margins_flat > 0.0).astype(float)))) * 100.0
    if not return_per_trial:
        return acc

    per_trial_m, per_trial_l, offset = [], [], 0
    for tr in eval_tr:
        nw = max(0, (tr["min_len"] - win_smp) // step_smp + 1)
        per_trial_m.append(margins_flat[offset:offset + nw])
        per_trial_l.append(np.ones(nw, dtype=np.int64))
        offset += nw
    assert offset == len(margins_flat), f"Window count mismatch: {offset} vs {len(margins_flat)}"
    return acc, per_trial_m, per_trial_l, margins_flat


def train_fold(
    cfg_name: str,
    eeg_bank: torch.Tensor,
    audio_bank: torch.Tensor,
    tr_trials: List[Dict],
    va_trials: List[Dict],
    te_trials: List[Dict],
    ckpt_8ch: Path,
    batch_size: int,
    patience: int,
    smoke_test: bool,
    device: torch.device,
    seed: int = 44,
    hop_sec: float = 2.0,
) -> Tuple[Dict, Dict, List[Dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    use_cuda = device.type == "cuda"

    g_tr, a_tr, b_tr, s_tr = build_window_indices(tr_trials, 5 * FS, int(hop_sec * FS), device)
    g_va, a_va, b_va, s_va = build_window_indices(va_trials, 5 * FS, int(hop_sec * FS), device)
    t_off = torch.arange(5 * FS, device=device).unsqueeze(0)

    model = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17).to(device)
    if cfg_name in ("A_transfer_frozen", "B_partial_finetune"):
        load_compatible_weights_from_8ch(model, ckpt_8ch)

    if smoke_test:
        stages = [("frozen_proj_only", 2, 3e-4)] if cfg_name == "A_transfer_frozen" else (
            [("frozen_proj_only", 1, 3e-4), ("unfreeze_partial", 1, 8e-5)] if cfg_name == "B_partial_finetune"
            else [("scratch", 2, 1.2e-4)]
        )
    else:
        stages = [("frozen_proj_only", 12, 3e-4)] if cfg_name == "A_transfer_frozen" else (
            [("frozen_proj_only", 4, 3e-4), ("unfreeze_partial", 8, 8e-5)] if cfg_name == "B_partial_finetune"
            else [("scratch", 12, 1.2e-4)]
        )

    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    best_val_acc, best_val_loss, best_weights = -1.0, float("inf"), deepcopy(model.state_dict())
    history, global_ep = [], 0
    n_tr, n_va = len(g_tr), len(g_va)

    for scope, n_ep, lr in stages:
        set_trainable_scope(model, scope)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = optim.AdamW(params, lr=lr, weight_decay=5e-2)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep), eta_min=1e-5)
        no_imp = 0

        for _ in range(n_ep):
            global_ep += 1
            model.train()
            perm = torch.randperm(n_tr, generator=gen, device=device)
            py_rng = np.random.default_rng(seed + global_ep)
            tr_loss_t = torch.zeros((), device=device)
            tr_corr_t = torch.zeros((), dtype=torch.long, device=device)
            tot_tr = 0
            for b0 in range(0, n_tr, batch_size):
                sel = perm[b0:b0 + batch_size]
                bx, bya, byb = gather_6ch_batch(eeg_bank, audio_bank, g_tr[sel], a_tr[sel], b_tr[sel], s_tr[sel], t_off)
                if py_rng.random() < 0.30:
                    mb = int(py_rng.integers(0, 17))
                    bya[:, mb, :], byb[:, mb, :] = 0.0, 0.0
                if py_rng.random() < 0.25:
                    ts = int(py_rng.integers(0, max(1, 5 * FS - 16)))
                    bya[:, :, ts:ts + 16], byb[:, :, ts:ts + 16] = 0.0, 0.0
                if py_rng.random() < 0.25:
                    mc = int(py_rng.integers(0, 12))
                    bx[:, mc, :] = 0.0
                swap = torch.rand(bx.size(0), generator=gen, device=device) > 0.5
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
                tr_loss_t += loss.detach() * bx.size(0)
                tr_corr_t += ((tsign * delta.detach()) > 0).sum()
                tot_tr += bx.size(0)
            sched.step()
            tr_loss, tr_corr = float(tr_loss_t.item()), int(tr_corr_t.item())

            model.eval()
            va_loss, va_corr, tot_va = 0.0, 0, 0
            with torch.no_grad():
                for b0 in range(0, n_va, 512):
                    sl = slice(b0, b0 + 512)
                    bx, bya, byb = gather_6ch_batch(eeg_bank, audio_bank, g_va[sl], a_va[sl], b_va[sl], s_va[sl], t_off)
                    with torch.amp.autocast("cuda", enabled=use_cuda):
                        delta, _, _ = model(bx, bya, byb)
                        p_corr = torch.sigmoid(delta / 0.5)
                        v_loss = (torch.clamp(1.0 - p_corr, 0.15, 1.0) * 0.5 * F.softplus((0.35 - delta) / 0.5)).mean()
                    va_loss += v_loss.item() * bx.size(0)
                    va_corr += int((delta > 0).sum().item())
                    tot_va += bx.size(0)

            v_acc, v_l = (va_corr / max(1, tot_va)) * 100.0, va_loss / max(1, tot_va)
            history.append({"epoch": global_ep, "scope": scope, "train_loss": tr_loss / max(1, tot_tr), "train_acc": tr_corr / max(1, tot_tr) * 100.0, "val_loss": v_l, "val_acc": v_acc})
            if (v_acc > best_val_acc) or (abs(v_acc - best_val_acc) < 1e-4 and v_l < best_val_loss):
                best_val_acc, best_val_loss, best_weights = v_acc, v_l, deepcopy(model.state_dict())
                no_imp = 0
            else:
                no_imp += 1
                if patience > 0 and no_imp >= patience:
                    break

    model.load_state_dict(best_weights)
    model.eval()

    t1_acc, margins, labels, flat_m = eval_batched_windows(model, eeg_bank, audio_bank, te_trials, 5.0, 0.5, device, "true", seed, return_per_trial=True)
    gt_str = np.where(np.concatenate(labels) == 1, "A", "B")

    leaky_trials = []
    for m_seq in margins:
        l_seq, rm = np.zeros_like(m_seq), 0.0
        for k, v in enumerate(m_seq):
            rm = 0.90 * rm + v
            l_seq[k] = rm
        leaky_trials.append(l_seq)
    leaky_acc = calculate_selective_metrics(np.where(np.concatenate(leaky_trials) >= 0, "A", "B"), gt_str)["selective_accuracy"] * 100.0

    # Fast StickyHysteresisGate over batched streaming margins
    t4_decs = []
    for m_seq in margins:
        gate = StickyHysteresisGate(alpha=0.85, threshold_switch=0.20, threshold_maintain=0.08, n_confirm=2)
        t4_decs.append(np.array([gate.update(float(v), is_artifact=False)["decision"] for v in m_seq]))
    m_t4 = calculate_selective_metrics(np.concatenate(t4_decs), gt_str)
    t4_acc = m_t4["selective_accuracy"] * 100.0 if m_t4["accepted_count"] > 0 else t1_acc
    t4_fsw = float(np.mean([compute_temporal_stability_metrics(d, np.where(l == 1, "A", "B"), 0.5)["false_switches_per_minute"] for d, l in zip(t4_decs, labels)]))

    y_true_sym = np.concatenate([np.ones(len(flat_m), dtype=int), np.zeros(len(flat_m), dtype=int)])
    y_pred_sym = np.concatenate([(flat_m >= 0).astype(int), (-flat_m >= 0).astype(int)])
    prec_c, rec_c, _, _ = precision_recall_fscore_support(y_true_sym, y_pred_sym, labels=[0, 1], average=None, zero_division=0)
    _, _, f1_mac, _ = precision_recall_fscore_support(y_true_sym, y_pred_sym, average="macro", zero_division=0)
    _, _, f1_wt, _ = precision_recall_fscore_support(y_true_sym, y_pred_sym, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true_sym, y_pred_sym, labels=[0, 1]).tolist()

    acc_10s = eval_batched_windows(model, eeg_bank, audio_bank, te_trials, 10.0, 10.0, device, "true", seed)
    acc_20s = eval_batched_windows(model, eeg_bank, audio_bank, te_trials, 20.0, 20.0, device, "true", seed)
    ctrl_zero = eval_batched_windows(model, eeg_bank, audio_bank, te_trials, 5.0, 5.0, device, "zero_eeg", seed)
    ctrl_shuf = eval_batched_windows(model, eeg_bank, audio_bank, te_trials, 5.0, 5.0, device, "shuffled_eeg_time", seed)
    ctrl_shuf_lab = eval_batched_windows(model, eeg_bank, audio_bank, te_trials, 5.0, 5.0, device, "shuffled_labels", seed)
    ctrl_swap = eval_batched_windows(model, eeg_bank, audio_bank, te_trials, 5.0, 5.0, device, "swap_ab", seed)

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
    return res, {k: v.detach().cpu() for k, v in best_weights.items()}, history


def _gpu_worker_run(
    gpu_id: int,
    cfg_name: str,
    task_items: List[Tuple[int, str]],
    preproc_dir: Path,
    audio_cache_dir: Path,
    ckpt_8ch: Path,
    batch_size: int,
    patience: int,
    smoke_test: bool,
    hop_sec: float,
) -> List[Tuple[str, Dict, Dict, List[Dict], float]]:
    """GIL-free process worker pinned to cuda:{gpu_id} (or CPU)."""
    dev = torch.device(f"cuda:{gpu_id}") if torch.cuda.is_available() else torch.device("cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.backends.cudnn.benchmark = True

    audio_dict = {
        p.name.replace("_17ch.npy", ".wav").lower(): np.load(p)
        for p in sorted(audio_cache_dir.glob("*_17ch.npy"))
    }
    subj_trials = {}
    for cp in sorted(preproc_dir.glob("*_6ch_db.npz"), key=lambda x: int(x.stem.split("_")[0][1:])):
        sid = cp.stem.split("_")[0].upper()
        npz = np.load(cp, allow_pickle=True)
        meta = json.loads(str(npz["meta_json"]))
        subj_trials[sid] = [
            {"trial_index": m["trial_index"], "eeg": npz[f"eeg_{i}"], "fa": m["fa"], "fb": m["fb"], "min_len": m["min_len"]}
            for i, m in enumerate(meta)
        ]

    eb, ab, idx_map = build_gpu_banks(subj_trials, audio_dict, dev)
    del subj_trials, audio_dict
    gc.collect()
    subjects = sorted(idx_map.keys(), key=lambda s: int(s[1:]))
    out = []
    for fi, te_sid in task_items:
        tr_trials, va_trials = [], []
        for s in subjects:
            if s == te_sid:
                continue
            for idx, tr in enumerate(idx_map[s]):
                (va_trials if idx % 10 == 0 else tr_trials).append(tr)
        tf0 = time.time()
        res, weights, hist = train_fold(cfg_name, eb, ab, tr_trials, va_trials, idx_map[te_sid], ckpt_8ch, batch_size, patience, smoke_test, dev, seed=44 + fi, hop_sec=hop_sec)
        dt = time.time() - tf0
        print(f"  [{cfg_name} GPU{gpu_id}] {te_sid:3s} ({dt:4.1f}s): Val={res['best_val_acc']:5.1f}% | T1={res['tier1_5s']:5.1f}% | Leaky={res['leaky_5s']:5.1f}% | Sticky={res['sticky_5s']:5.1f}% ({res['sticky_fsw_per_min']:.2f}/m) | 10s={res['acc_10s']:5.1f}% | 20s={res['acc_20s']:5.1f}% | ShufEEG={res['ctrl_shuf_eeg']:5.1f}% | Zero={res['ctrl_zero_eeg']:5.1f}%", flush=True)
        out.append((te_sid, res, weights, hist, dt))
    return out


def main():
    parser = argparse.ArgumentParser(description="Experiment 43: DTU 6-Ch NeuroConformer LOSO (GPU-Bank + Multi-Process T4x2)")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--checkpoint-8ch", type=Path, default=REPO_ROOT / "checkpoints" / "hybrid_neuro_conformer_seed44.pt")
    parser.add_argument("--configs", type=str, nargs="+", default=["A_transfer_frozen", "B_partial_finetune", "C_scratch"])
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hop-sec", type=float, default=2.0)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--subjects", type=str, nargs="+", default=None)
    parser.add_argument("--smoke-test", action="store_true", help="Fast end-to-end verification (S1 only, 2 epochs/config)")
    args = parser.parse_args()

    t0 = time.time()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"[COMPUTE] GPUs={n_gpus} ({[torch.cuda.get_device_name(i) for i in range(n_gpus)]}), CPUs={os.cpu_count()} | batch_size={args.batch_size}, hop_sec={args.hop_sec}")

    out_dir = args.output_root / ("experiment43_6ch_dtu_smoke" if args.smoke_test else "experiment43_6ch_dtu")
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_cache_dir = args.output_root / "gammatone_17ch_cache"
    preproc_dir = args.output_root / "dtu_6ch_preproc_cache"

    eeg_files = discover_dtu_subjects(args.eeg_root)
    mapping = load_audio_mapping(args.mapping_path)
    audio_idx = index_audio_files(args.audio_root)
    needed_wavs = sorted({
        p for mp in eeg_files for t in range(60)
        for p in resolve_trial_audio_pair(mapping, audio_idx, mp.stem.upper(), t)[:2] if p is not None
    }, key=lambda x: x.name.lower())
    gammatone_cache = precompute_audio_cache_parallel(needed_wavs, audio_cache_dir, mode="17ch", audio_lowpass_hz=8.0, target_fs=int(TARGET_FS_HZ), n_jobs=-1)
    audio_lens = {k: v.shape[1] for k, v in gammatone_cache.items()}
    del gammatone_cache
    gc.collect()

    print(f"[PREPROC] Loading/caching {len(eeg_files)} DTU subjects in parallel for {TARGET_CHANNELS}...")
    all_sids = [
        sid for sid, _ in Parallel(n_jobs=min(4, os.cpu_count() or 2), prefer="threads")(
            delayed(prepare_or_load_dtu_6ch_subject)(mp, mapping, audio_idx, audio_lens, preproc_dir) for mp in eeg_files
        )
    ]

    subjects = sorted(all_sids, key=lambda s: int(s[1:]))
    eval_subjects = ["S1"] if args.smoke_test else [s for s in subjects if not args.subjects or s in {x.upper() for x in args.subjects}]
    tasks = list(enumerate(eval_subjects))
    n_workers = min(max(1, n_gpus), len(tasks))
    all_summary, best_overall_val, best_overall_cfg, best_overall_weights = {}, -1.0, None, None

    ctx = mp.get_context("spawn")
    for cfg_name in args.configs:
        print(f"\n=== EXPERIMENT 43 ({'SMOKE' if args.smoke_test else 'FULL'}): {cfg_name} ({len(tasks)} folds across {n_workers} process worker(s)) ===", flush=True)
        cfg_res, cfg_hist = {}, {}

        if n_workers <= 1:
            results = _gpu_worker_run(0, cfg_name, tasks, preproc_dir, audio_cache_dir, args.checkpoint_8ch, args.batch_size, args.patience, args.smoke_test, args.hop_sec)
        else:
            shards = [tasks[i::n_workers] for i in range(n_workers)]
            with ctx.Pool(processes=n_workers) as pool:
                nested = pool.starmap(
                    _gpu_worker_run,
                    [(g, cfg_name, shards[g], preproc_dir, audio_cache_dir, args.checkpoint_8ch, args.batch_size, args.patience, args.smoke_test, args.hop_sec) for g in range(n_workers)],
                )
            results = [item for sub in nested for item in sub]

        for te_sid, res, weights, hist, _ in results:
            cfg_res[te_sid] = res
            cfg_hist[te_sid] = hist
            if res["best_val_acc"] > best_overall_val:
                best_overall_val, best_overall_cfg, best_overall_weights = res["best_val_acc"], cfg_name, weights

        scalar_keys = [k for k, v in next(iter(cfg_res.values())).items() if not isinstance(v, list)]
        means = {k: round(float(np.mean([v[k] for v in cfg_res.values()])), 2) for k in scalar_keys}
        total_cm = np.sum([np.array(v["confusion_matrix"]) for v in cfg_res.values()], axis=0).tolist()
        all_summary[cfg_name] = {"means": means, "confusion_matrix_total": total_cm, "per_subject": cfg_res}
        pd.DataFrame.from_dict(cfg_res, orient="index").to_csv(out_dir / f"{cfg_name}_per_subject.csv")
        (out_dir / f"{cfg_name}_curves.json").write_text(json.dumps(cfg_hist, indent=2), encoding="utf-8")

    if best_overall_weights is not None:
        torch.save(best_overall_weights, out_dir / "best_6ch_neuroconformer.pt")
    (out_dir / "experiment43_summary.json").write_text(json.dumps({"smoke_test": args.smoke_test, "best_config_by_val": best_overall_cfg, "total_sec": round(time.time() - t0, 1), "configs": all_summary}, indent=2), encoding="utf-8")
    print(f"\n=== EXPERIMENT 43 SUMMARY ({time.time() - t0:.1f}s total) ===")
    for c, st in all_summary.items():
        m = st["means"]
        print(f"  {c:20s}: Val={m['best_val_acc']:5.2f}% | T1={m['tier1_5s']:5.2f}% | Leaky={m['leaky_5s']:5.2f}% | Sticky={m['sticky_5s']:5.2f}% | 10s={m['acc_10s']:5.2f}% | 20s={m['acc_20s']:5.2f}% | MacroF1={m['macro_f1']:5.2f}%")


if __name__ == "__main__":
    main()
