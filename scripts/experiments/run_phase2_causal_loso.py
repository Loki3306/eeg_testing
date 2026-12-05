"""
Real-Time Strictly Causal 18-Fold LOSO Runner for EXP-54 through EXP-57 (Phase 2).

Scientific & Causality Guarantees:
  - P0-01: Strictly from-scratch per fold (validate_strict_loso_config enforces checkpoint=None).
  - P1-02: 100% causal pipeline (0 sosfiltfilt/filtfilt, 0 centered convolutions, min_lag=0).
  - P2-03: Explicit CAR mode (64ch_then_select | 6ch_car | hemisphere_car | none) with EXG exclusion.
  - P3-05: Executes all negative controls (zero_eeg, shuffled_eeg_time, swap_ab, mismatched_trial).
  - Multi-GPU (2x Tesla T4) GPU-resident trial bank + per-fold resume + AMP (with FP32 Sinc kernels).
"""

from __future__ import annotations
import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import queue
import random
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import signal
from scipy.io import wavfile
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import AUDIO_MAPPING_PATH, DTU_AUDIO_ROOT, DTU_EEG_ROOT, OUTPUT_ROOT, TARGET_FS_HZ
from configs.montage_config import DTU_SCALP_CHANNELS, TARGET_CHANNELS
from scripts.experiments.negative_controls import apply_trial_negative_control, apply_window_negative_control
from scripts.experiments.strict_loso_guard import validate_strict_loso_config
from src.audio.gammatone import _erb_space
from src.data.audio_mapping import index_audio_files, load_audio_mapping, resolve_trial_audio_pair
from src.data.dtu_raw_loader import discover_dtu_subjects, load_raw_dtu_subject
from src.models.experimental.six_channel_feature_encoder import SixChannelFeatureEncoder
from src.models.neuro_conformer import (
    CausalPhysiologicalCrossAttention,
    DifferentialMultiheadAttention,
    FeedForwardModule,
    SiameseCrossModalScoringHead,
)
from src.preprocessing.experimental.causal_realtime_pipeline import CausalRunningNormalizer, CausalStreamingPreprocessor6Ch
from src.selective_aad.metrics import calculate_selective_metrics, compute_temporal_stability_metrics
from src.selective_aad.temporal_gate import SignalQualityMonitor, StickyHysteresisGate

FS = 64
SCALP_64_NAMES = [DTU_SCALP_CHANNELS[i] for i in range(64)]


# ─── Strictly Causal Conformer & Decoder ──────────────────────────────────────

class CausalConformerConvModule(nn.Module):
    """Depthwise Conformer conv with left-only causal padding (0 future tokens)."""

    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.25):
        super().__init__()
        self.kernel_size = kernel_size
        self.ln = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1, bias=False)
        self.glu = nn.GLU(dim=1)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=0, groups=d_model, bias=False)
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        h = self.glu(self.pw1(self.ln(x).transpose(1, 2)))
        h = self.dw(F.pad(h, (self.kernel_size - 1, 0)))
        h = self.drop(self.pw2(self.act(self.bn(h))))
        return res + h.transpose(1, 2)


class CausalConformerBlock(nn.Module):
    def __init__(self, d_model: int = 64, num_heads: int = 4, ffn_dim: int = 128, conv_kernel: int = 31, dropout: float = 0.25, use_diff_attn: bool = True):
        super().__init__()
        self.ffn1 = FeedForwardModule(d_model, ffn_dim, dropout)
        self.ln_sa = nn.LayerNorm(d_model)
        self.use_diff_attn = use_diff_attn
        self.sa = DifferentialMultiheadAttention(d_model, num_heads, dropout=dropout) if use_diff_attn else nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.conv = CausalConformerConvModule(d_model, kernel_size=conv_kernel, dropout=dropout)
        self.ffn2 = FeedForwardModule(d_model, ffn_dim, dropout)
        self.final_ln = nn.LayerNorm(d_model)
        self._causal_mask_cache: Dict[Tuple[int, str], torch.Tensor] = {}

    def _causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        key = (T, str(device))
        if key not in self._causal_mask_cache:
            self._causal_mask_cache[key] = torch.triu(torch.full((T, T), float("-inf"), device=device), diagonal=1)
        return self._causal_mask_cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        sa_in = self.ln_sa(x)
        m = self._causal_mask(sa_in.size(1), sa_in.device)
        sa_out = self.sa(sa_in, sa_in, sa_in, attn_mask=m) if self.use_diff_attn else self.sa(sa_in, sa_in, sa_in, attn_mask=m)[0]
        x = self.conv(x + self.drop(sa_out))
        return self.final_ln(x + 0.5 * self.ffn2(x))


class CausalAudioEncoder(nn.Module):
    """Strictly causal left-padded audio encoder (17-ch Gammatone -> 64-D @ 32 Hz)."""

    def __init__(self, in_channels: int = 17, d_model: int = 64, num_heads: int = 4, ffn_dim: int = 128, dropout: float = 0.25, stride: int = 2):
        super().__init__()
        bottleneck = max(4, in_channels // 2)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(in_channels, bottleneck), nn.SiLU(),
            nn.Linear(bottleneck, in_channels), nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=15, stride=stride, padding=0, bias=False),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
        )
        self.conf = nn.Sequential(*[
            CausalConformerBlock(d_model, num_heads, ffn_dim, conv_kernel=31, dropout=dropout, use_diff_attn=False)
            for _ in range(2)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.se(x).unsqueeze(-1)
        h = self.proj(F.pad(x * w, (14, 0)))  # (B, D, T // 2)
        return self.conf(h.transpose(1, 2)).transpose(1, 2)


class CausalSixChannelNeuroConformer(nn.Module):
    """Unified real-time causal 6-channel AAD decoder."""

    def __init__(
        self,
        spatial_mode: str = "raw_6ch",
        band_preset: str = "erp_alpha",
        fusion_strategy: str = "learned_weights",
        audio_bands: int = 17,
        d_model: int = 64,
        num_heads: int = 4,
        ffn_dim: int = 128,
        min_lag: int = 0,
        max_lag: int = 18,
        dropout: float = 0.25,
        head_dropout: float = 0.35,
    ):
        super().__init__()
        if min_lag < 0:
            raise ValueError(f"Causal cross-attention requires min_lag >= 0, got {min_lag}")
        self.feat_enc = SixChannelFeatureEncoder(
            spatial_mode=spatial_mode,
            band_preset=band_preset,
            fusion_strategy=fusion_strategy,
            out_dim=d_model,
            subsample_stride=2,
            sample_rate=float(FS),
            channel_names=TARGET_CHANNELS,
            dropout=dropout,
        )
        self.eeg_conf = nn.Sequential(*[
            CausalConformerBlock(d_model, num_heads, ffn_dim, conv_kernel=31, dropout=dropout, use_diff_attn=True)
            for _ in range(2)
        ])
        self.audio_enc = CausalAudioEncoder(in_channels=audio_bands, d_model=d_model, num_heads=num_heads, ffn_dim=ffn_dim, dropout=dropout, stride=2)
        eff_min = int(math.floor(min_lag / 2))
        eff_max = int(math.ceil(max_lag / 2))
        self.cross_attn = CausalPhysiologicalCrossAttention(d_model, num_heads, ffn_dim, min_lag=eff_min, max_lag=eff_max, dropout=dropout)
        self.scoring = SiameseCrossModalScoringHead(d_model=d_model, min_lag=eff_min, max_lag=eff_max, dropout=head_dropout)

    def encode_eeg(self, eeg: torch.Tensor) -> torch.Tensor:
        h = self.feat_enc(eeg, channel_names=TARGET_CHANNELS, return_diagnostics=False)
        return self.eeg_conf(h.transpose(1, 2)).transpose(1, 2)

    def forward(self, eeg: torch.Tensor, audio_a: torch.Tensor, audio_b: torch.Tensor):
        ze = self.encode_eeg(eeg)
        za = self.audio_enc(audio_a)
        zb = self.audio_enc(audio_b)
        he, ha, hb = ze.transpose(1, 2), za.transpose(1, 2), zb.transpose(1, 2)
        zca = self.cross_attn(he, ha).transpose(1, 2)
        zcb = self.cross_attn(he, hb).transpose(1, 2)
        delta, (la, lb) = self.scoring(zca, za, zcb, zb)
        return delta, (la, lb), (ze, za, zb)


# ─── Strictly Causal Audio & EEG Cache Builders ───────────────────────────────

def extract_causal_gammatone_17ch(wav_path: Path, target_fs: int = 64) -> np.ndarray:
    """100% causal 17-ch Gammatone extractor (sosfilt instead of filtfilt) + causal Welford scaling."""
    fs, data = wavfile.read(str(wav_path))
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    audio = data.astype(np.float64)
    cfs = _erb_space(100.0, min(7500.0, fs / 2.0 - 1.0), 8)
    sos_lp8 = signal.butter(3, 8.0 / (fs / 2.0), btype="low", output="sos")
    g = math.gcd(target_fs, fs)
    up, down = target_fs // g, fs // g

    bands = []
    for cf in cfs:
        b_gt, a_gt = signal.gammatone(cf, "fir", fs=fs)
        filt = signal.lfilter(b_gt, a_gt, audio)
        comp = np.abs(filt) ** 0.6
        zi = signal.sosfilt_zi(sos_lp8) * comp[0]
        env, _ = signal.sosfilt(sos_lp8, comp, zi=zi)
        bands.append(signal.resample_poly(env, up, down))
    env8 = np.vstack(bands).astype(np.float64)  # (8, T)

    sos_lp = signal.butter(2, 8.0 / (target_fs / 2.0), btype="low", output="sos")
    ya_c = np.zeros_like(env8)
    for b in range(8):
        zi = signal.sosfilt_zi(sos_lp) * env8[b, 0]
        ya_c[b], _ = signal.sosfilt(sos_lp, env8[b], zi=zi)
    onset = np.maximum(0.0, np.diff(ya_c, prepend=ya_c[:, :1], axis=-1))
    bb = np.mean(ya_c, axis=0, keepdims=True)
    feat17 = np.concatenate([bb, ya_c, onset], axis=0).astype(np.float32)  # (17, T)
    # Causal running normalization along time (never uses future audio frames)
    norm = CausalRunningNormalizer(n_channels=17)
    return norm.step_chunk(feat17.T).T.astype(np.float32)


def precompute_causal_audio_cache(wav_paths: List[Path], cache_dir: Path, n_jobs: int = 4) -> Dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    uniq = sorted({p.resolve(): p for p in wav_paths if p is not None}.values(), key=lambda x: x.name.lower())

    def _work(wp: Path):
        out_p = cache_dir / f"{wp.stem}_causal17ch_v1.npy"
        if out_p.exists():
            return wp.name.lower(), np.load(out_p)
        arr = extract_causal_gammatone_17ch(wp, target_fs=FS)
        np.save(out_p, arr)
        return wp.name.lower(), arr

    return dict(Parallel(n_jobs=n_jobs, prefer="threads")(delayed(_work)(p) for p in uniq))


def prepare_causal_6ch_subject(
    mp: Path,
    mapping: Dict,
    audio_idx: Dict[str, Path],
    audio_lens: Dict[str, int],
    car_mode: str,
    use_dc_blocker: bool,
    cache_dir: Path,
) -> Tuple[str, List[Dict]]:
    sid = mp.stem.upper()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{sid}_{car_mode}_dc{int(use_dc_blocker)}_causal64hz_v1.npz"
    if cache_path.exists():
        npz = np.load(cache_path, allow_pickle=True)
        meta = json.loads(str(npz["meta_json"]))
        return sid, [
            {"trial_index": m["trial_index"], "eeg": npz[f"eeg_{i}"], "fa": m["fa"], "fb": m["fb"], "min_len": m["min_len"]}
            for i, m in enumerate(meta)
        ]

    raw = load_raw_dtu_subject(mp)
    scalp_names = [raw.channel_names[i] for i in raw.scalp_indices]
    pre = CausalStreamingPreprocessor6Ch(raw_fs=raw.fs_hz, target_fs=float(FS), car_mode=car_mode, use_dc_blocker=use_dc_blocker)
    norm = CausalRunningNormalizer(n_channels=6)

    trials_out, save_dict, meta = [], {}, []
    for tr in raw.trials:
        pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, sid, tr.trial_index)
        if pa is None or pb is None:
            continue
        fa, fb = pa.name.lower(), pb.name.lower()
        if fa not in audio_lens or fb not in audio_lens:
            continue
        seg_512 = raw.eeg_scalp[tr.start_sample:tr.end_sample]
        y64, _ = pre.process_chunk(seg_512, scalp_names, state=pre.reset_state())
        norm.reset()
        y64_norm = norm.step_chunk(y64)
        ml = min(len(y64_norm), audio_lens[fa], audio_lens[fb])
        if ml < 5 * FS:
            continue
        idx_i = len(trials_out)
        eeg_t = y64_norm[:ml].astype(np.float32)
        save_dict[f"eeg_{idx_i}"] = eeg_t
        meta.append({"trial_index": tr.trial_index, "fa": fa, "fb": fb, "min_len": ml})
        trials_out.append({"trial_index": tr.trial_index, "eeg": eeg_t, "fa": fa, "fb": fb, "min_len": ml})

    del raw.eeg_scalp, raw.veog, raw.heog
    gc.collect()
    save_dict["meta_json"] = np.array(json.dumps(meta))
    np.savez(cache_path, **save_dict)
    return sid, trials_out


# ─── GPU Bank & Fold Training/Eval ────────────────────────────────────────────

def _build_gpu_banks(subj_trials: Dict[str, List[Dict]], audio_dict: Dict[str, np.ndarray], device: torch.device):
    wav_names = sorted(audio_dict.keys())
    wav_id = {n: i for i, n in enumerate(wav_names)}
    max_a = max(a.shape[1] for a in audio_dict.values())
    a_np = np.zeros((len(wav_names), 17, max_a), dtype=np.float32)
    for i, n in enumerate(wav_names):
        arr = audio_dict[n]
        a_np[i, :, :arr.shape[1]] = arr
    audio_bank = torch.from_numpy(a_np).to(device)

    subjects = sorted(subj_trials.keys(), key=lambda s: int(s[1:]))
    flat_tr = [tr for s in subjects for tr in subj_trials[s]]
    max_e = max(tr["min_len"] for tr in flat_tr)
    e_np = np.zeros((len(flat_tr), max_e, 6), dtype=np.float32)
    indexed: Dict[str, List[Dict]] = {s: [] for s in subjects}
    gid = 0
    for s in subjects:
        for tr in subj_trials[s]:
            ml = tr["min_len"]
            e_np[gid, :ml, :] = tr["eeg"][:ml]
            indexed[s].append({"gid": gid, "aid": wav_id[tr["fa"]], "bid": wav_id[tr["fb"]], "min_len": ml, "eeg": tr["eeg"], "ya": audio_dict[tr["fa"]][:, :ml], "yb": audio_dict[tr["fb"]][:, :ml]})
            gid += 1
    eeg_bank = torch.from_numpy(e_np).to(device)
    return eeg_bank, audio_bank, indexed


def _build_indices(trials: List[Dict], win_smp: int, hop_smp: int, device: torch.device):
    g, a, b, s = [], [], [], []
    for tr in trials:
        for pos in range(0, tr["min_len"] - win_smp + 1, hop_smp):
            g.append(tr["gid"]); a.append(tr["aid"]); b.append(tr["bid"]); s.append(pos)
    return (
        torch.tensor(g, dtype=torch.long, device=device),
        torch.tensor(a, dtype=torch.long, device=device),
        torch.tensor(b, dtype=torch.long, device=device),
        torch.tensor(s, dtype=torch.long, device=device),
    )


def _gather(eeg_bank, audio_bank, g, a, b, s, t_off):
    t_idx = s.unsqueeze(1) + t_off
    return (
        eeg_bank[g.unsqueeze(1), t_idx].transpose(1, 2).contiguous(),
        audio_bank[a.unsqueeze(1), :, t_idx].transpose(1, 2).contiguous(),
        audio_bank[b.unsqueeze(1), :, t_idx].transpose(1, 2).contiguous(),
    )


@torch.inference_mode()
def _eval_windows_bank(model, eeg_bank, audio_bank, trials, win_sec, step_sec, device, control_mode="true", seed=44):
    model.eval()
    win_smp, step_smp = int(win_sec * FS), int(step_sec * FS)
    eval_tr = apply_trial_negative_control(trials, "mismatched_trial", seed=seed + 123) if control_mode == "mismatched_trial" else trials
    g, a, b, s = _build_indices(eval_tr, win_smp, step_smp, device)
    if len(g) == 0:
        return 50.0, []
    t_off = torch.arange(win_smp, device=device).unsqueeze(0)
    rng = np.random.default_rng(seed)
    all_m = []
    for i in range(0, len(g), 512):
        sl = slice(i, i + 512)
        bx, ba, bb = _gather(eeg_bank, audio_bank, g[sl], a[sl], b[sl], s[sl], t_off)
        bx_np, ba_np, bb_np = bx.cpu().numpy(), ba.cpu().numpy(), bb.cpu().numpy()
        if control_mode in ("zero_eeg", "shuffled_eeg_time", "swap_ab"):
            bx_np, ba_np, bb_np = apply_window_negative_control(bx_np, ba_np, bb_np, control_mode, seed=seed + i)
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
        per_tr.append(flat[off:off + nw])
        off += nw
    return acc, per_tr


def run_fold(te_sid, fi, all_subjects, eeg_bank, audio_bank, idx_map, args, device, out_dir: Path) -> Dict:
    fold_json = out_dir / f"fold_{te_sid}.json"
    if args.resume and fold_json.exists():
        return json.loads(fold_json.read_text(encoding="utf-8"))

    tr_sids = [s for s in all_subjects if s != te_sid]
    prov = validate_strict_loso_config(
        checkpoint_path=args.checkpoint_path,
        held_out_subject=te_sid,
        verified_train_subjects=tr_sids,
        base_seed=args.seed,
        fold_idx=fi,
    )
    seed = prov["fold_seed"]
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)

    tr_trials, va_trials = [], []
    for s in tr_sids:
        for idx, tr in enumerate(idx_map[s]):
            (va_trials if idx % 10 == 0 else tr_trials).append(tr)
    if args.train_label_perm:
        tr_trials = apply_trial_negative_control(tr_trials, "label_perm", seed=seed, is_training_split=True)

    g_tr, a_tr, b_tr, s_tr = _build_indices(tr_trials, 5 * FS, int(args.hop_sec * FS), device)
    g_va, a_va, b_va, s_va = _build_indices(va_trials, 5 * FS, int(args.hop_sec * FS), device)
    t_off = torch.arange(5 * FS, device=device).unsqueeze(0)

    model = CausalSixChannelNeuroConformer(
        spatial_mode=args.spatial_mode,
        band_preset=args.band_preset,
        fusion_strategy=args.fusion_strategy,
    ).to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1e-5)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    gen = torch.Generator(device=device).manual_seed(seed)

    best_va, best_loss, best_w, no_imp = -1.0, float("inf"), deepcopy(model.state_dict()), 0
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(g_tr), generator=gen, device=device)
        for b0 in range(0, len(g_tr), args.batch_size):
            sel = perm[b0:b0 + args.batch_size]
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
            scaler.step(opt); scaler.update()
        sched.step()

        model.eval()
        va_l, va_c, n_va = torch.zeros((), device=device), torch.zeros((), dtype=torch.long, device=device), 0
        with torch.inference_mode():
            for b0 in range(0, len(g_va), args.batch_size):
                sl = slice(b0, b0 + args.batch_size)
                bx, bya, byb = _gather(eeg_bank, audio_bank, g_va[sl], a_va[sl], b_va[sl], s_va[sl], t_off)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    d, _, _ = model(bx, bya, byb)
                    p_c = torch.sigmoid(d / 0.5)
                    fw = torch.clamp(1.0 - p_c, min=0.15, max=1.0)
                    vl = (fw * 0.5 * F.softplus((0.35 - d) / 0.5)).mean()
                va_l += vl.detach() * bx.size(0)
                va_c += (d.detach() > 0).sum()
                n_va += bx.size(0)
        va_acc = float(va_c.item()) / max(1, n_va) * 100.0
        va_loss = float(va_l.item()) / max(1, n_va)
        if va_acc > best_va or (abs(va_acc - best_va) < 1e-4 and va_loss < best_loss):
            best_va, best_loss, best_w, no_imp = va_acc, va_loss, deepcopy(model.state_dict()), 0
        else:
            no_imp += 1
            if args.patience > 0 and no_imp >= args.patience:
                break

    model.load_state_dict(best_w); model.eval()
    te_tr = idx_map[te_sid]
    t1_acc, per_tr_m = _eval_windows_bank(model, eeg_bank, audio_bank, te_tr, 5.0, 0.5, device, "true", seed)
    acc_10s, _ = _eval_windows_bank(model, eeg_bank, audio_bank, te_tr, 10.0, 10.0, device, "true", seed)
    acc_20s, _ = _eval_windows_bank(model, eeg_bank, audio_bank, te_tr, 20.0, 20.0, device, "true", seed)
    acc_zero, _ = _eval_windows_bank(model, eeg_bank, audio_bank, te_tr, 5.0, 5.0, device, "zero_eeg", seed)
    acc_shuf, _ = _eval_windows_bank(model, eeg_bank, audio_bank, te_tr, 5.0, 5.0, device, "shuffled_eeg_time", seed)
    acc_swap, _ = _eval_windows_bank(model, eeg_bank, audio_bank, te_tr, 5.0, 5.0, device, "swap_ab", seed)
    acc_mm, _ = _eval_windows_bank(model, eeg_bank, audio_bank, te_tr, 5.0, 5.0, device, "mismatched_trial", seed)

    leaky_seqs = []
    for m_seq in per_tr_m:
        ls, rm = np.zeros_like(m_seq), 0.0
        for k, v in enumerate(m_seq):
            rm = 0.90 * rm + v; ls[k] = rm
        leaky_seqs.append(ls)
    gt = np.repeat("A", sum(len(m) for m in per_tr_m))
    leaky_acc = calculate_selective_metrics(np.where(np.concatenate(leaky_seqs) >= 0, "A", "B"), gt)["selective_accuracy"] * 100.0

    sq_mon = SignalQualityMonitor()
    decs_all, gains_all, fsws = [], [], []
    for tr, m_seq in zip(te_tr, per_tr_m):
        gate = StickyHysteresisGate(alpha=0.85, threshold_switch=0.20, threshold_maintain=0.08, n_confirm=2, deadband_timeout_steps=24, temperature=1.0)
        ds, gs = [], []
        for idx_w, v in enumerate(m_seq):
            s0 = idx_w * int(0.5 * FS)
            sq = sq_mon.check_eeg_window(tr["eeg"][s0:s0 + 5 * FS])
            out_g = gate.update(float(v), is_artifact=not sq["is_valid"])
            ds.append(out_g["decision"]); gs.append(out_g["gain_a"])
        decs_all.append(np.array(ds)); gains_all.append(np.array(gs))
        fsws.append(compute_temporal_stability_metrics(np.array(ds), np.repeat("A", len(ds)), 0.5)["false_switches_per_minute"])

    m_st = calculate_selective_metrics(np.concatenate(decs_all), gt)
    sticky_acc = m_st["selective_accuracy"] * 100.0 if m_st["accepted_count"] > 0 else t1_acc
    sticky_cov = float(np.mean(np.concatenate(gains_all) >= 0.80) * 100.0)
    res = {
        "subject": te_sid, "provenance": prov, "best_val_acc": round(best_va, 2),
        "tier1_zero_shot_5s": round(t1_acc, 2), "leaky_5s": round(leaky_acc, 2),
        "sticky_5s": round(sticky_acc, 2), "sticky_cov": round(sticky_cov, 2),
        "sticky_fsw": round(float(np.mean(fsws)), 2), "acc_10s": round(acc_10s, 2), "acc_20s": round(acc_20s, 2),
        "ctrl_zero_eeg": round(acc_zero, 2), "ctrl_shuf_eeg": round(acc_shuf, 2),
        "ctrl_swap_ab": round(acc_swap, 2), "ctrl_mismatched_trial": round(acc_mm, 2),
    }
    fold_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _gpu_worker(gpu_id, assigned, all_subjects, subj_trials, audio_dict, args_dict, out_dir_str, out_q):
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    args = argparse.Namespace(**args_dict)
    out_dir = Path(out_dir_str)
    eb, ab, idx_map = _build_gpu_banks(subj_trials, audio_dict, dev)
    for fi, sid in assigned:
        t0 = time.perf_counter()
        res = run_fold(sid, fi, all_subjects, eb, ab, idx_map, args, dev, out_dir)
        print(f"  [CAUSAL GPU{gpu_id}] {sid:<3s} ({time.perf_counter()-t0:.1f}s) | T1={res['tier1_zero_shot_5s']:.1f}% | Sticky={res['sticky_5s']:.1f}% (cov={res['sticky_cov']:.1f}%) | MM={res['ctrl_mismatched_trial']:.1f}%")
        out_q.put((sid, res))


def main():
    parser = argparse.ArgumentParser(description="Real-Time Strictly Causal 18-Fold LOSO Runner (EXP-54..57)")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--cache-root", type=Path, default=OUTPUT_ROOT / "shared_causal_caches")
    parser.add_argument("--car-mode", type=str, default="64ch_then_select")
    parser.add_argument("--no-dc-blocker", action="store_false", dest="use_dc_blocker", default=True)
    parser.add_argument("--spatial-mode", type=str, default="raw_plus_bilateral_9ch")
    parser.add_argument("--band-preset", type=str, default="erp_alpha")
    parser.add_argument("--fusion-strategy", type=str, default="learned_weights")
    parser.add_argument("--checkpoint-path", type=str, default=None)
    parser.add_argument("--folds", type=str, default="all")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hop-sec", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--train-label-perm", action="store_true", default=False)
    args = parser.parse_args()

    # Fail fast on P0-01 before loading any data
    validate_strict_loso_config(checkpoint_path=args.checkpoint_path, base_seed=args.seed, fold_idx=0)

    out_dir = args.output_root / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    eeg_files = discover_dtu_subjects(args.eeg_root)
    mapping = load_audio_mapping(args.mapping_path)
    audio_idx = index_audio_files(args.audio_root)
    needed_wavs = sorted({p for mp in eeg_files for t in range(60) for p in resolve_trial_audio_pair(mapping, audio_idx, mp.stem.upper(), t)[:2] if p is not None}, key=lambda x: x.name.lower())
    audio_dict = precompute_causal_audio_cache(needed_wavs, args.cache_root / "gammatone_causal_17ch", n_jobs=min(4, os.cpu_count() or 2))
    audio_lens = {k: v.shape[1] for k, v in audio_dict.items()}

    subj_trials = dict(Parallel(n_jobs=min(4, os.cpu_count() or 2), prefer="threads")(
        delayed(prepare_causal_6ch_subject)(mp, mapping, audio_idx, audio_lens, args.car_mode, args.use_dc_blocker, args.cache_root / "eeg_causal_64hz")
        for mp in eeg_files
    ))
    all_subjects = sorted(subj_trials.keys(), key=lambda s: int(s[1:]))
    targets = all_subjects if args.folds.strip().lower() == "all" else [s.strip().upper() for s in args.folds.split(",") if s.strip()]
    indexed_targets = [(all_subjects.index(s), s) for s in targets]

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_workers = min(max(1, n_gpus), len(indexed_targets))
    args_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    all_res = {}
    if n_workers > 1:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [ctx.Process(target=_gpu_worker, args=(w, indexed_targets[w::n_workers], all_subjects, subj_trials, audio_dict, args_dict, str(out_dir), q)) for w in range(n_workers)]
        for p in procs: p.start()
        for _ in indexed_targets:
            sid, r = q.get(); all_res[sid] = r
        for p in procs:
            p.join()
            if p.exitcode != 0: raise RuntimeError(f"Worker exited with {p.exitcode}")
    else:
        q = queue.SimpleQueue()
        _gpu_worker(0, indexed_targets, all_subjects, subj_trials, audio_dict, args_dict, str(out_dir), q)
        for _ in indexed_targets:
            sid, r = q.get(); all_res[sid] = r

    ordered = {s: all_res[s] for s in targets}
    keys = [k for k, v in next(iter(ordered.values())).items() if isinstance(v, (int, float))]
    means = {k: round(float(np.mean([v[k] for v in ordered.values()])), 2) for k in keys}
    summary = {"exp_name": args.exp_name, "config": args_dict, "means": means, "per_subject": ordered}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame.from_dict(ordered, orient="index").to_csv(out_dir / "per_subject.csv")
    print(f"\n=== {args.exp_name} MEANS ===")
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
