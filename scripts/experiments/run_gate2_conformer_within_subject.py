"""
Gate 2 Isolated Runner: Actual `CausalSixChannelNeuroConformer` (340,092 params) under LOTO & LOBO.

Preserves the exact frozen `CausalSixChannelNeuroConformer` architecture, `softplus` focal margin
loss, optimizer, scheduler, and `EXP-54 Arm C` hyperparameters (`car_mode='none'`,
`raw_plus_bilateral_9ch`, `erp_alpha`, `learned_weights`) while enforcing:
  1. Six-physical-channel selection (`FT7, T7, TP7, FT8, T8, TP8`) BEFORE preprocessing.
  2. Physical uV quality monitoring (`PhysicalUVQualityMonitor`) BEFORE causal Welford z-scoring.
  3. Exact trial-disjoint inner validation (LOTO) and story-block-disjoint inner validation (LOBO).
  4. All 5 negative controls (`zero_eeg`, `shuffled_eeg_time`, `swap_ab`, `mismatched_trial`, `time_shift_10s`)
     plus `acc_5s_nonoverlap` to verify `acc_5s_nonoverlap + ctrl_swap_ab == 100.0%`.
  5. Staged execution: `pilot` (4 representative folds + multi-seed), `lobo` (98 folds), `loto` (1,080 folds).
"""

from __future__ import annotations
import argparse
from copy import deepcopy
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import subprocess
import sys
import time
import tracemalloc
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import torch
import torch.nn.functional as F
import torch.optim as optim

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import AUDIO_MAPPING_PATH, DTU_AUDIO_ROOT, DTU_EEG_ROOT, OUTPUT_ROOT
from configs.montage_config import TARGET_CHANNELS
from scripts.experiments.negative_controls import _derangement, apply_window_negative_control
from scripts.experiments.run_phase2_causal_loso import (
    CausalSixChannelNeuroConformer,
    precompute_causal_audio_cache,
)
from src.data.audio_mapping import index_audio_files, load_audio_mapping, resolve_trial_audio_pair
from src.data.dtu_raw_loader import discover_dtu_subjects, load_raw_dtu_subject
from src.evaluation.causal_ridge_diagnostic import identify_and_validate_story_blocks
from src.preprocessing.experimental.causal_realtime_pipeline import CausalRunningNormalizer
from src.preprocessing.experimental.hardware_compatible_causal_preproc import (
    PhysicalUVQualityMonitor,
    StrictCausalHardwarePreprocessor,
    extract_strict_6ch_physical_uv,
)
from src.selective_aad.metrics import calculate_selective_metrics, compute_temporal_stability_metrics
from src.selective_aad.temporal_gate import StickyHysteresisGate

FS = 64
VALID_PROTOCOLS = ("pilot", "lobo", "loto")


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _peak_rss_mb() -> float:
    status_p = Path("/proc/self/status")
    if status_p.exists():
        for line in status_p.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:") or line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / 1024.0, 2)
    _, peak = tracemalloc.get_traced_memory()
    return round(peak / (1024.0 * 1024.0), 2)


# ─── Subject Preparation (Strict 6-Ch Pre-Preproc + Physical uV Quality) ──────

def prepare_gate2_subject(
    mp_file: Path,
    subj_block_info: Dict,
    mapping: Dict,
    audio_idx: Dict[str, Path],
    audio_lens: Dict[str, int],
    cache_dir: Path,
) -> Tuple[str, List[Dict]]:
    sid = mp_file.stem.upper()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{sid}_gate2_strict6ch_none_dc1_{FS}hz_v1.npz"
    t_meta_by_idx = {t["trial_index"]: t for t in subj_block_info["trials"]}

    if cache_path.exists():
        npz = np.load(cache_path, allow_pickle=True)
        meta = json.loads(str(npz["meta_json"]))
        out = []
        for i, m in enumerate(meta):
            eeg_norm = npz[f"eeg_{i}"]
            eeg_uv = npz[f"eeg_uv_{i}"]
            if eeg_norm.ndim != 2 or eeg_norm.shape[1] != 6:
                raise ValueError(f"Cached EEG for {sid} trial {i} violated 6-ch contract: {eeg_norm.shape}")
            fa, fb = m["fa"], m["fb"]
            if fa not in audio_lens or fb not in audio_lens:
                continue
            ml = min(len(eeg_norm), audio_lens[fa], audio_lens[fb])
            if ml < 20 * FS:
                continue
            tm = t_meta_by_idx[int(m["trial_index"])]
            out.append(
                {
                    "trial_index": int(m["trial_index"]),
                    "block_id": int(tm["block_id"]),
                    "attended_story": tm["attended_story"],
                    "eeg": eeg_norm[:ml],
                    "eeg_uv": eeg_uv[:ml],
                    "fa": fa,
                    "fb": fb,
                    "min_len": int(ml),
                }
            )
        return sid, out

    raw = load_raw_dtu_subject(mp_file)
    scalp_names = [raw.channel_names[i] for i in raw.scalp_indices]
    pre = StrictCausalHardwarePreprocessor(raw_fs=int(round(raw.fs_hz)), target_fs=FS, car_mode="none", use_dc_blocker=True)
    norm = CausalRunningNormalizer(n_channels=6)

    trials_out, save_dict, meta = [], {}, []
    for tr in raw.trials:
        pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, sid, tr.trial_index)
        if pa is None or pb is None:
            continue
        fa, fb = pa.name.lower(), pb.name.lower()
        if fa not in audio_lens or fb not in audio_lens:
            continue
        seg_6_uv = extract_strict_6ch_physical_uv(raw.eeg_scalp[tr.start_sample : tr.end_sample], scalp_names, input_unit="uV")
        y64_uv, _ = pre.process_chunk(seg_6_uv, state=pre.reset_state())
        norm.reset()
        y64_norm = norm.step_chunk(y64_uv)
        ml = min(len(y64_norm), audio_lens[fa], audio_lens[fb])
        if ml < 20 * FS:
            continue
        idx_i = len(trials_out)
        arr_norm = y64_norm[:ml].astype(np.float32)
        arr_uv = y64_uv[:ml].astype(np.float32)
        tm = t_meta_by_idx[int(tr.trial_index)]
        save_dict[f"eeg_{idx_i}"] = arr_norm
        save_dict[f"eeg_uv_{idx_i}"] = arr_uv
        meta.append({"trial_index": int(tr.trial_index), "fa": fa, "fb": fb, "min_len": int(ml)})
        trials_out.append(
            {
                "trial_index": int(tr.trial_index),
                "block_id": int(tm["block_id"]),
                "attended_story": tm["attended_story"],
                "eeg": arr_norm,
                "eeg_uv": arr_uv,
                "fa": fa,
                "fb": fb,
                "min_len": int(ml),
            }
        )

    del raw.eeg_scalp, raw.veog, raw.heog
    gc.collect()
    save_dict["meta_json"] = np.array(json.dumps(meta))
    np.savez(cache_path, **save_dict)
    return sid, trials_out


# ─── Split Builders (Strictly Disjoint Train / Inner-Val / Outer-Test) ─────────

def build_loto_fold_splits(trials: List[Dict], test_trial_idx: int) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Returns `(train_trials, val_trials, test_trials)` for one LOTO outer fold with
    strictly disjoint trial IDs across all three partitions.
    """
    test_trials = [t for t in trials if t["trial_index"] == test_trial_idx]
    if len(test_trials) != 1:
        raise ValueError(f"Expected 1 test trial for trial_index={test_trial_idx}, got {len(test_trials)}")
    rem = [t for t in trials if t["trial_index"] != test_trial_idx]
    if len(rem) < 5:
        raise ValueError(f"LOTO requires >= 5 remaining trials for inner split, got {len(rem)}")

    val_trials = [t for i, t in enumerate(rem) if i % 10 == 0]
    if not val_trials:
        val_trials = [rem[0]]
    val_ids = {t["trial_index"] for t in val_trials}
    train_trials = [t for t in rem if t["trial_index"] not in val_ids]

    assert not ({t["trial_index"] for t in train_trials} & val_ids)
    assert test_trial_idx not in {t["trial_index"] for t in train_trials} | val_ids
    return train_trials, val_trials, test_trials


def build_lobo_fold_splits(trials: List[Dict], test_block_id: int) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Returns `(train_trials, val_trials, test_trials)` for one LOBO outer fold with
    strictly disjoint story-block IDs across all three partitions.
    """
    test_trials = [t for t in trials if t["block_id"] == test_block_id]
    if not test_trials:
        raise ValueError(f"No trials found for test_block_id={test_block_id}")
    rem_blocks = sorted({t["block_id"] for t in trials if t["block_id"] != test_block_id})
    if len(rem_blocks) < 2:
        raise ValueError(f"LOBO requires >= 2 remaining story blocks for inner split, got {rem_blocks}")

    # Deterministically rotate validation block across remaining blocks so every block-disjoint split is valid
    val_block_id = rem_blocks[test_block_id % len(rem_blocks)]
    val_trials = [t for t in trials if t["block_id"] == val_block_id]
    train_trials = [t for t in trials if t["block_id"] not in (test_block_id, val_block_id)]

    tr_b = {t["block_id"] for t in train_trials}
    va_b = {t["block_id"] for t in val_trials}
    te_b = {t["block_id"] for t in test_trials}
    assert not (tr_b & va_b) and not (tr_b & te_b) and not (va_b & te_b)
    return train_trials, val_trials, test_trials


# ─── Single-Subject GPU Bank & Window Evaluation ──────────────────────────────

def _build_subject_gpu_bank(trials: List[Dict], audio_dict: Dict[str, np.ndarray], device: torch.device):
    wav_names = sorted({tr["fa"] for tr in trials} | {tr["fb"] for tr in trials})
    wav_id = {n: i for i, n in enumerate(wav_names)}
    max_a = max(audio_dict[n].shape[1] for n in wav_names)
    a_np = np.zeros((len(wav_names), 17, max_a), dtype=np.float32)
    for i, n in enumerate(wav_names):
        arr = audio_dict[n]
        a_np[i, :, : arr.shape[1]] = arr
    audio_bank = torch.from_numpy(a_np).to(device)

    max_e = max(tr["min_len"] for tr in trials)
    e_np = np.zeros((len(trials), max_e, 6), dtype=np.float32)
    bank_trials: List[Dict] = []
    for gid, tr in enumerate(trials):
        ml = tr["min_len"]
        if tr["eeg"].shape[1] != 6:
            raise ValueError(f"Six-channel contract violation: {tr['eeg'].shape}")
        e_np[gid, :ml, :] = tr["eeg"][:ml]
        bank_trials.append(
            {
                "trial_index": tr["trial_index"],
                "block_id": tr["block_id"],
                "attended_story": tr["attended_story"],
                "gid": gid,
                "aid": wav_id[tr["fa"]],
                "bid": wav_id[tr["fb"]],
                "min_len": ml,
                "eeg_uv": tr["eeg_uv"][:ml],
            }
        )
    eeg_bank = torch.from_numpy(e_np).to(device)
    return eeg_bank, audio_bank, bank_trials


def _build_indices(trials: List[Dict], win_smp: int, hop_smp: int, device: torch.device):
    g, a, b, s, ml = [], [], [], [], []
    for tr in trials:
        for pos in range(0, tr["min_len"] - win_smp + 1, hop_smp):
            g.append(tr["gid"])
            a.append(tr["aid"])
            b.append(tr["bid"])
            s.append(pos)
            ml.append(tr["min_len"])
    return (
        torch.tensor(g, dtype=torch.long, device=device),
        torch.tensor(a, dtype=torch.long, device=device),
        torch.tensor(b, dtype=torch.long, device=device),
        torch.tensor(s, dtype=torch.long, device=device),
        torch.tensor(ml, dtype=torch.long, device=device),
    )


def _gather(eeg_bank, audio_bank, g, a, b, s, t_off):
    t_idx = s.unsqueeze(1) + t_off
    bx = eeg_bank[g.unsqueeze(1), t_idx].transpose(1, 2).contiguous()
    assert bx.ndim == 3 and bx.shape[1] == 6, f"Six-channel contract violation: {bx.shape}"
    return (
        bx,
        audio_bank[a.unsqueeze(1), :, t_idx].transpose(1, 2).contiguous(),
        audio_bank[b.unsqueeze(1), :, t_idx].transpose(1, 2).contiguous(),
    )


@torch.inference_mode()
def _eval_windows_bank(
    model: CausalSixChannelNeuroConformer,
    eeg_bank: torch.Tensor,
    audio_bank: torch.Tensor,
    test_trials: List[Dict],
    mm_partner_map: Dict[int, Dict],
    win_sec: float,
    step_sec: float,
    device: torch.device,
    control_mode: str = "true",
    seed: int = 44,
):
    model.eval()
    win_smp, step_smp = int(win_sec * FS), int(step_sec * FS)
    if control_mode == "mismatched_trial":
        eval_tr = []
        for tr in test_trials:
            pt = mm_partner_map[tr["trial_index"]]
            ntr = dict(tr)
            ntr["aid"] = pt["aid"]
            ntr["bid"] = pt["bid"]
            ntr["min_len"] = min(int(tr["min_len"]), int(pt["min_len"]))
            eval_tr.append(ntr)
    else:
        eval_tr = test_trials

    g, a, b, s, ml = _build_indices(eval_tr, win_smp, step_smp, device)
    if len(g) == 0:
        return 50.0, []
    t_off = torch.arange(win_smp, device=device).unsqueeze(0)
    span = torch.clamp(ml - win_smp + 1, min=1)
    s_shift = (s + 10 * FS) % span

    all_m = []
    for i in range(0, len(g), 512):
        sl = slice(i, i + 512)
        bx, ba, bb = _gather(eeg_bank, audio_bank, g[sl], a[sl], b[sl], s[sl], t_off)
        if control_mode == "time_shift_10s":
            ba = audio_bank[a[sl].unsqueeze(1), :, s_shift[sl].unsqueeze(1) + t_off].transpose(1, 2).contiguous()
            bb = audio_bank[b[sl].unsqueeze(1), :, s_shift[sl].unsqueeze(1) + t_off].transpose(1, 2).contiguous()
        elif control_mode in ("zero_eeg", "shuffled_eeg_time", "swap_ab"):
            bx_np, ba_np, bb_np = apply_window_negative_control(
                bx.cpu().numpy(), ba.cpu().numpy(), bb.cpu().numpy(), control_mode, seed=seed + i
            )
            bx = torch.from_numpy(bx_np).to(device, non_blocking=True)
            ba = torch.from_numpy(ba_np).to(device, non_blocking=True)
            bb = torch.from_numpy(bb_np).to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            d, _, _ = model(bx, ba, bb)
        all_m.append(d.float().cpu().numpy())

    flat = np.concatenate(all_m)
    acc = float(np.mean(np.where(np.abs(flat) < 1e-6, 0.5, (flat > 0.0).astype(float)))) * 100.0
    per_tr, off = [], 0
    for tr in eval_tr:
        nw = max(0, (tr["min_len"] - win_smp) // step_smp + 1)
        per_tr.append(flat[off : off + nw])
        off += nw
    return acc, per_tr


def run_single_within_fold(
    sid: str,
    fold_tag: str,
    protocol: str,
    train_trials: List[Dict],
    val_trials: List[Dict],
    test_trials: List[Dict],
    mm_partner_map: Dict[int, Dict],
    eeg_bank: torch.Tensor,
    audio_bank: torch.Tensor,
    args,
    seed: int,
    device: torch.device,
    out_dir: Path,
) -> Dict:
    fold_json = out_dir / f"fold_{sid}_{fold_tag}_seed{seed}.json"
    if args.resume and fold_json.exists():
        return json.loads(fold_json.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    win_smp = 5 * FS
    hop_smp = int(args.hop_sec * FS)
    g_tr, a_tr, b_tr, s_tr, _ = _build_indices(train_trials, win_smp, hop_smp, device)
    g_va, a_va, b_va, s_va, _ = _build_indices(val_trials, win_smp, hop_smp, device)
    t_off = torch.arange(win_smp, device=device).unsqueeze(0)

    # Exact frozen EXP-54 Arm C CausalSixChannelNeuroConformer (340,092 params)
    model = CausalSixChannelNeuroConformer(
        spatial_mode="raw_plus_bilateral_9ch",
        band_preset="erp_alpha",
        fusion_strategy="learned_weights",
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1e-5)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    gen = torch.Generator(device=device).manual_seed(seed)

    best_va, best_loss, best_w, best_ep, no_imp = -1.0, float("inf"), deepcopy(model.state_dict()), 0, 0
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(g_tr), generator=gen, device=device)
        tr_l, tr_c, n_tr = 0.0, 0, 0
        for b0 in range(0, len(g_tr), args.batch_size):
            sel = perm[b0 : b0 + args.batch_size]
            bx, bya, byb = _gather(eeg_bank, audio_bank, g_tr[sel], a_tr[sel], b_tr[sel], s_tr[sel], t_off)
            swap = torch.rand(bx.size(0), generator=gen, device=device) > 0.5
            c1 = torch.where(swap[:, None, None], byb, bya)
            c2 = torch.where(swap[:, None, None], bya, byb)
            tsign = torch.where(swap, -1.0, 1.0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                delta, _, _ = model(bx, c1, c2)
                p_c = torch.sigmoid((tsign * delta) / 0.5)
                fw = torch.clamp(1.0 - p_c, min=0.15, max=1.0)
                loss = (fw * 0.5 * F.softplus((0.35 - tsign * delta) / 0.5)).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            tr_l += float(loss.detach().item()) * bx.size(0)
            tr_c += int(((tsign * delta.detach()) > 0).sum().item())
            n_tr += bx.size(0)
        sched.step()

        model.eval()
        va_l, va_c, n_va = 0.0, 0, 0
        with torch.inference_mode():
            for b0 in range(0, len(g_va), args.batch_size):
                sl = slice(b0, b0 + args.batch_size)
                bx, bya, byb = _gather(eeg_bank, audio_bank, g_va[sl], a_va[sl], b_va[sl], s_va[sl], t_off)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    d, _, _ = model(bx, bya, byb)
                    p_c = torch.sigmoid(d / 0.5)
                    fw = torch.clamp(1.0 - p_c, min=0.15, max=1.0)
                    vl = (fw * 0.5 * F.softplus((0.35 - d) / 0.5)).mean()
                va_l += float(vl.detach().item()) * bx.size(0)
                va_c += int((d.detach() > 0).sum().item())
                n_va += bx.size(0)
        tr_acc = 100.0 * tr_c / max(1, n_tr)
        tr_loss = tr_l / max(1, n_tr)
        va_acc = 100.0 * va_c / max(1, n_va)
        va_loss = va_l / max(1, n_va)
        history.append(
            {
                "epoch": ep,
                "train_loss": round(tr_loss, 4),
                "train_acc": round(tr_acc, 2),
                "val_loss": round(va_loss, 4),
                "val_acc": round(va_acc, 2),
            }
        )
        if va_acc > best_va or (abs(va_acc - best_va) < 1e-4 and va_loss < best_loss):
            best_va, best_loss, best_w, best_ep, no_imp = va_acc, va_loss, deepcopy(model.state_dict()), ep, 0
        else:
            no_imp += 1
            if args.patience > 0 and no_imp >= args.patience:
                break

    model.load_state_dict(best_w)
    model.eval()
    ckpt_bytes = 0
    if args.save_checkpoints:
        ckpt_p = out_dir / f"ckpt_{sid}_{fold_tag}_seed{seed}.pt"
        torch.save({"state_dict": best_w, "seed": seed, "protocol": protocol, "best_epoch": best_ep}, ckpt_p)
        ckpt_bytes = ckpt_p.stat().st_size

    t1_acc, per_tr_m = _eval_windows_bank(model, eeg_bank, audio_bank, test_trials, mm_partner_map, 5.0, 0.5, device, "true", seed)
    acc_5s_nonov, _ = _eval_windows_bank(model, eeg_bank, audio_bank, test_trials, mm_partner_map, 5.0, 5.0, device, "true", seed)
    acc_10s, _ = _eval_windows_bank(model, eeg_bank, audio_bank, test_trials, mm_partner_map, 10.0, 10.0, device, "true", seed)
    acc_20s, _ = _eval_windows_bank(model, eeg_bank, audio_bank, test_trials, mm_partner_map, 20.0, 20.0, device, "true", seed)
    acc_zero, _ = _eval_windows_bank(model, eeg_bank, audio_bank, test_trials, mm_partner_map, 5.0, 5.0, device, "zero_eeg", seed)
    acc_shuf, _ = _eval_windows_bank(model, eeg_bank, audio_bank, test_trials, mm_partner_map, 5.0, 5.0, device, "shuffled_eeg_time", seed)
    acc_swap, _ = _eval_windows_bank(model, eeg_bank, audio_bank, test_trials, mm_partner_map, 5.0, 5.0, device, "swap_ab", seed)
    acc_mm, _ = _eval_windows_bank(model, eeg_bank, audio_bank, test_trials, mm_partner_map, 5.0, 5.0, device, "mismatched_trial", seed)
    acc_sh10, _ = _eval_windows_bank(model, eeg_bank, audio_bank, test_trials, mm_partner_map, 5.0, 5.0, device, "time_shift_10s", seed)

    uv_mon = PhysicalUVQualityMonitor()
    decs_all, gains_all, fsws = [], [], []
    for tr, m_seq in zip(test_trials, per_tr_m):
        gate = StickyHysteresisGate(alpha=0.85, threshold_switch=0.20, threshold_maintain=0.08, n_confirm=2, deadband_timeout_steps=24, temperature=1.0)
        ds, gs = [], []
        for idx_w, v in enumerate(m_seq):
            s0 = idx_w * int(0.5 * FS)
            q = uv_mon.check_uv_window(tr["eeg_uv"][s0 : s0 + win_smp])
            out_g = gate.update(float(v), is_artifact=not bool(q["is_valid"]))
            ds.append(out_g["decision"])
            gs.append(out_g["gain_a"])
        decs_all.append(np.array(ds))
        gains_all.append(np.array(gs))
        fsws.append(compute_temporal_stability_metrics(np.array(ds), np.repeat("A", len(ds)), 0.5)["false_switches_per_minute"])

    gt = np.repeat("A", sum(len(m) for m in per_tr_m))
    m_st = calculate_selective_metrics(np.concatenate(decs_all), gt)
    sticky_acc = m_st["selective_accuracy"] * 100.0 if m_st["accepted_count"] > 0 else t1_acc
    sticky_cov = float(np.mean(np.concatenate(gains_all) >= 0.80) * 100.0)

    peak_gpu_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
    res = {
        "subject": sid,
        "fold_tag": fold_tag,
        "protocol": protocol,
        "seed": seed,
        "param_count": param_count,
        "n_train_trials": len(train_trials),
        "n_val_trials": len(val_trials),
        "n_test_trials": len(test_trials),
        "n_train_windows": int(len(g_tr)),
        "n_val_windows": int(len(g_va)),
        "best_epoch": best_ep,
        "epochs_run": len(history),
        "best_val_acc": round(best_va, 2),
        "train_acc_at_best": history[best_ep - 1]["train_acc"] if best_ep > 0 else 0.0,
        "tier1_zero_shot_5s": round(t1_acc, 2),
        "acc_5s_nonoverlap": round(acc_5s_nonov, 2),
        "sticky_5s": round(sticky_acc, 2),
        "sticky_cov": round(sticky_cov, 2),
        "sticky_fsw": round(float(np.mean(fsws)), 2),
        "acc_10s": round(acc_10s, 2),
        "acc_20s": round(acc_20s, 2),
        "ctrl_zero_eeg": round(acc_zero, 2),
        "ctrl_shuf_eeg": round(acc_shuf, 2),
        "ctrl_swap_ab": round(acc_swap, 2),
        "ctrl_mismatched_trial": round(acc_mm, 2),
        "ctrl_time_shift_10s": round(acc_sh10, 2),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "peak_gpu_mb": peak_gpu_mb,
        "peak_cpu_mb": _peak_rss_mb(),
        "ckpt_bytes": ckpt_bytes,
        "history": history,
    }
    fold_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _gpu_subject_worker(gpu_id, job_list, subj_trials, audio_dict, args_dict, out_dir_str, out_q):
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    args = argparse.Namespace(**args_dict)
    out_dir = Path(out_dir_str)

    # Group jobs by subject so each subject's GPU bank is built ONCE
    by_subj: Dict[str, List[Tuple]] = {}
    for job in job_list:
        by_subj.setdefault(job[0], []).append(job)

    for sid, s_jobs in by_subj.items():
        eb, ab, bank_tr = _build_subject_gpu_bank(subj_trials[sid], audio_dict, dev)
        rng = np.random.default_rng(args.seed + 123)
        perm = _derangement(len(bank_tr), rng)
        mm_map = {bank_tr[i]["trial_index"]: bank_tr[int(perm[i])] for i in range(len(bank_tr))}

        for _, proto, fold_tag, target_id, seed in s_jobs:
            if proto == "loto":
                tr_l, va_l, te_l = build_loto_fold_splits(bank_tr, target_id)
            else:
                tr_l, va_l, te_l = build_lobo_fold_splits(bank_tr, target_id)
            res = run_single_within_fold(
                sid, fold_tag, proto, tr_l, va_l, te_l, mm_map, eb, ab, args, seed, dev, out_dir
            )
            print(
                f"  [GATE2 GPU{gpu_id}] {sid} {fold_tag} s{seed} ({res['wall_sec']:.1f}s, {res['peak_gpu_mb']:.0f}MB) | "
                f"Tr={res['train_acc_at_best']:.1f}% Val={res['best_val_acc']:.1f}% | "
                f"T1={res['tier1_zero_shot_5s']:.1f}% | Sticky={res['sticky_5s']:.1f}% (cov={res['sticky_cov']:.1f}%) | "
                f"MM={res['ctrl_mismatched_trial']:.1f}% Sh10={res['ctrl_time_shift_10s']:.1f}% Swap+5s={res['acc_5s_nonoverlap']+res['ctrl_swap_ab']:.1f}%"
            )
            out_q.put(res)


def main():
    parser = argparse.ArgumentParser(description="Gate 2 Actual 6-Ch NeuroConformer LOTO / LOBO Runner")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--protocol", type=str, required=True, choices=VALID_PROTOCOLS)
    parser.add_argument("--subjects", type=str, default="all")
    parser.add_argument("--seeds", type=str, default="44")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT / "gate2")
    parser.add_argument("--cache-root", type=Path, default=OUTPUT_ROOT / "shared_causal_caches")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hop-sec", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--save-checkpoints", action="store_true", default=False)
    args = parser.parse_args()

    tracemalloc.start()
    t0 = time.perf_counter()
    out_dir = args.output_root / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    mapping = load_audio_mapping(args.mapping_path)
    block_report = identify_and_validate_story_blocks(mapping)

    eeg_files = discover_dtu_subjects(args.eeg_root)
    audio_idx = index_audio_files(args.audio_root)
    needed_wavs = sorted(
        {p for mp_f in eeg_files for t in range(60) for p in resolve_trial_audio_pair(mapping, audio_idx, mp_f.stem.upper(), t)[:2] if p is not None},
        key=lambda x: x.name.lower(),
    )
    n_jobs = min(4, os.cpu_count() or 2)
    audio_dict = precompute_causal_audio_cache(needed_wavs, args.cache_root / "gammatone_causal_17ch", n_jobs=n_jobs)
    audio_lens = {k: v.shape[1] for k, v in audio_dict.items()}

    all_sids = sorted([mp_f.stem.upper() for mp_f in eeg_files], key=lambda s: int(s[1:]))
    if args.protocol == "pilot":
        target_sids = ["S15", "S1", "S8", "S7"]
    elif args.subjects.strip().lower() == "all":
        target_sids = all_sids
    else:
        target_sids = [s.strip().upper() for s in args.subjects.split(",") if s.strip()]

    target_files = [mp_f for mp_f in eeg_files if mp_f.stem.upper() in set(target_sids)]
    subj_trials = dict(
        Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(prepare_gate2_subject)(
                mp_f, block_report[mp_f.stem.upper()], mapping, audio_idx, audio_lens, args.cache_root / "gate2_eeg_6ch"
            )
            for mp_f in target_files
        )
    )

    seed_list = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    jobs: List[Tuple] = []
    if args.protocol == "pilot":
        for sd in seed_list:
            jobs.append(("S15", "loto", "loto_t0", 0, sd))
            jobs.append(("S1", "loto", "loto_t0", 0, sd))
            jobs.append(("S8", "lobo", "lobo_b0", 0, sd))
            jobs.append(("S7", "lobo", "lobo_b0", 0, sd))
    elif args.protocol == "lobo":
        for sid in target_sids:
            for b_id in sorted({t["block_id"] for t in subj_trials[sid]}):
                for sd in seed_list:
                    jobs.append((sid, "lobo", f"lobo_b{b_id}", b_id, sd))
    elif args.protocol == "loto":
        for sid in target_sids:
            for tr in subj_trials[sid]:
                tid = tr["trial_index"]
                for sd in seed_list:
                    jobs.append((sid, "loto", f"loto_t{tid}", tid, sd))

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_workers = min(max(1, n_gpus), len(jobs))
    args_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}

    # Partition jobs by subject across workers so each subject bank is built once per worker
    worker_lists: List[List[Tuple]] = [[] for _ in range(n_workers)]
    subj_order = sorted({j[0] for j in jobs}, key=lambda s: int(s[1:]))
    if len(subj_order) >= n_workers:
        for idx_s, s in enumerate(subj_order):
            worker_lists[idx_s % n_workers].extend([j for j in jobs if j[0] == s])
    else:
        for idx_j, j in enumerate(jobs):
            worker_lists[idx_j % n_workers].append(j)

    all_res: List[Dict] = []
    if n_workers > 1:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [
            ctx.Process(target=_gpu_subject_worker, args=(w, worker_lists[w], subj_trials, audio_dict, args_dict, str(out_dir), q))
            for w in range(n_workers)
            if worker_lists[w]
        ]
        for p in procs:
            p.start()
        for _ in range(len(jobs)):
            all_res.append(q.get())
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker exited with {p.exitcode}")
    else:
        q = queue.SimpleQueue()
        _gpu_subject_worker(0, jobs, subj_trials, audio_dict, args_dict, str(out_dir), q)
        for _ in range(len(jobs)):
            all_res.append(q.get())

    df_folds = pd.DataFrame([{k: v for k, v in r.items() if k != "history"} for r in all_res])
    df_folds.to_csv(out_dir / "per_fold_results.csv", index=False)

    summary = {
        "exp_name": args.exp_name,
        "protocol": args.protocol,
        "git_commit": _git_commit(),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "n_folds_completed": len(all_res),
        "config": args_dict,
        "mean_fold_wall_sec": round(float(df_folds["wall_sec"].mean()), 2),
        "max_gpu_mb": round(float(df_folds["peak_gpu_mb"].max()), 2),
        "max_cpu_mb": round(float(df_folds["peak_cpu_mb"].max()), 2),
        "means": {
            k: round(float(df_folds[k].mean()), 2)
            for k in (
                "train_acc_at_best", "best_val_acc", "tier1_zero_shot_5s", "acc_5s_nonoverlap",
                "sticky_5s", "sticky_cov", "sticky_fsw", "acc_10s", "acc_20s",
                "ctrl_zero_eeg", "ctrl_shuf_eeg", "ctrl_swap_ab", "ctrl_mismatched_trial", "ctrl_time_shift_10s",
            )
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== GATE 2 {args.exp_name} ({args.protocol}) SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
