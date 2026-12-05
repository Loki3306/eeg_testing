"""
Isolated Six-Physical-Channel Causal LOSO Runner for Group A (Stage 0, A1, A2) & Group B OOF Export.

Enforces all Phase 2 + Group A review requirements without modifying frozen baseline files:
  1. Six-physical-channel contract BEFORE preprocessing (`extract_strict_6ch_raw` + `StrictSixChannelPreprocessor`).
     Forbids `64ch_then_select` and rejects any EEG input not matching `(T, 6)` / `(B, 6, T)`.
  2. Strict modality separation: audio features (`9ch` | `17ch` | `20ch`) enter ONLY `CausalAudioEncoder`.
  3. Modes:
       - `baseline_armC`  : Exact paired EXP-54 Arm C model (`SiameseCrossModalScoringHead`, `17ch` audio) + OOF logit export.
       - `a1_competitive` : `CompetitiveNullCalibratedHead` + 3-term competitive/null loss on `17ch` audio.
       - `a2_env9`        : `CompetitiveNullCalibratedHead` + strictly causal `9ch` envelope-only audio.
       - `a2_ref17`       : `CompetitiveNullCalibratedHead` + strictly causal `17ch` envelope+onset audio.
       - `a2_event20`     : `CompetitiveNullCalibratedHead` + strictly causal `20ch` envelope+onset+flux+mod audio.
  4. Saves per-fold `fold_<sid>.json`, `logits_<sid>.npz` (for CPU-only Group B), and `checkpoint_<sid>.pt`.
  5. Evaluates predeclared `T1`-primary screening gate when `--paired-baseline-dir` is provided.
"""

from __future__ import annotations
import argparse
from copy import deepcopy
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import signal
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import AUDIO_MAPPING_PATH, DTU_AUDIO_ROOT, DTU_EEG_ROOT, OUTPUT_ROOT
from configs.montage_config import TARGET_CHANNELS, resolve_channel_indices
from scripts.experiments.negative_controls_extended import (
    apply_trial_negative_control,
    apply_window_negative_control,
    circular_shift_trial_audio,
)
from scripts.experiments.run_phase2_causal_loso import (
    CausalAudioEncoder,
    CausalConformerBlock,
    precompute_causal_audio_cache,
)
from scripts.experiments.strict_loso_guard import validate_strict_loso_config
from src.audio.causal_event_features import AUDIO_MODE_CHANNELS, precompute_a2_audio_cache
from src.data.audio_mapping import index_audio_files, load_audio_mapping, resolve_trial_audio_pair
from src.data.dtu_raw_loader import discover_dtu_subjects, load_raw_dtu_subject
from src.models.experimental.competitive_scoring_head import (
    CompetitiveNullCalibratedHead,
    compute_competitive_null_loss,
    enforce_6ch_eeg_tensor,
)
from src.models.experimental.six_channel_feature_encoder import SixChannelFeatureEncoder
from src.models.neuro_conformer import CausalPhysiologicalCrossAttention, SiameseCrossModalScoringHead
from src.preprocessing.experimental.causal_realtime_pipeline import (
    CausalPreprocState,
    CausalRunningNormalizer,
    CausalStreamingPreprocessor6Ch,
)
from src.selective_aad.metrics import calculate_selective_metrics, compute_temporal_stability_metrics
from src.selective_aad.temporal_gate import SignalQualityMonitor, StickyHysteresisGate

FS = 64
VALID_MODES = ("baseline_armC", "a1_competitive", "a2_env9", "a2_ref17", "a2_event20")
FORBIDDEN_SIX_CH_CAR_MODES = ("64ch_then_select",)


# ─── Six-Physical-Channel Pre-Preprocessing Contract ──────────────────────────

def extract_strict_6ch_raw(eeg_scalp: np.ndarray, scalp_channel_names: Sequence[str]) -> np.ndarray:
    """
    Slices ONLY FT7, T7, TP7, FT8, T8, TP8 from raw acquisition array BEFORE any
    filtering, referencing, decimation, or normalization. Non-target channels are discarded.
    """
    if eeg_scalp.ndim != 2:
        raise ValueError(f"Expected 2D (T, C) raw EEG array, got {eeg_scalp.shape}")
    if len(scalp_channel_names) != eeg_scalp.shape[1]:
        raise ValueError(
            f"scalp_channel_names length ({len(scalp_channel_names)}) != eeg columns ({eeg_scalp.shape[1]})"
        )
    idx_6 = resolve_channel_indices(list(scalp_channel_names), TARGET_CHANNELS)
    raw_6 = np.asarray(eeg_scalp[:, idx_6], dtype=np.float32, order="C")
    assert raw_6.shape == (eeg_scalp.shape[0], 6)
    if not np.isfinite(raw_6).all():
        raise ValueError("Selected 6-channel raw EEG contains NaN or Inf values.")
    return raw_6


class StrictSixChannelPreprocessor:
    """
    Causal preprocessor wrapper that strictly accepts ONLY 6-channel inputs `(T, 6)`
    in `TARGET_CHANNELS` order and forbids 64-channel CAR modes.
    """

    def __init__(self, raw_fs: float = 512.0, target_fs: float = 64.0, car_mode: str = "none", use_dc_blocker: bool = True):
        if car_mode in FORBIDDEN_SIX_CH_CAR_MODES:
            raise ValueError(
                f"Six-channel contract forbids car_mode='{car_mode}'. Allowed: ('none', '6ch_car', 'hemisphere_car')."
            )
        self.car_mode = car_mode
        self._inner = CausalStreamingPreprocessor6Ch(
            raw_fs=raw_fs, target_fs=target_fs, car_mode=car_mode, use_dc_blocker=use_dc_blocker
        )

    def reset_state(self) -> CausalPreprocState:
        return self._inner.reset_state()

    def process_chunk(
        self, eeg_6ch: np.ndarray, state: Optional[CausalPreprocState] = None
    ) -> Tuple[np.ndarray, CausalPreprocState]:
        if eeg_6ch.ndim != 2 or eeg_6ch.shape[1] != 6:
            raise ValueError(
                f"StrictSixChannelPreprocessor requires shape (T, 6) for {TARGET_CHANNELS}, got {eeg_6ch.shape}"
            )
        return self._inner.process_chunk(eeg_6ch, TARGET_CHANNELS, state=state)


def compute_causal_alpha_lateralization_series(eeg_64hz: np.ndarray, win_smp: int = 320, step_smp: int = 32) -> np.ndarray:
    """
    Computes causal 8-13 Hz hemispheric alpha lateralization (P_left - P_right) / (P_left + P_right + eps)
    from strictly 6-channel EEG `(T, 6)` (`L = [0,1,2]`, `R = [3,4,5]`) for Group B ablation B2.
    """
    if eeg_64hz.ndim != 2 or eeg_64hz.shape[1] != 6:
        raise ValueError(f"Expected (T, 6) 64 Hz EEG, got {eeg_64hz.shape}")
    if len(eeg_64hz) < win_smp:
        return np.zeros((0,), dtype=np.float32)
    sos_alpha = signal.butter(2, [8.0 / (FS / 2.0), 13.0 / (FS / 2.0)], btype="bandpass", output="sos")
    zi = signal.sosfilt_zi(sos_alpha)[:, :, None] * eeg_64hz[0:1, :].astype(np.float64)
    alpha_ts, _ = signal.sosfilt(sos_alpha, eeg_64hz.astype(np.float64), axis=0, zi=zi)
    pwr = alpha_ts ** 2
    out = []
    for pos in range(0, len(eeg_64hz) - win_smp + 1, step_smp):
        seg = pwr[pos : pos + win_smp]
        p_l = float(np.mean(seg[:, :3]))
        p_r = float(np.mean(seg[:, 3:]))
        out.append((p_l - p_r) / (p_l + p_r + 1e-8))
    return np.asarray(out, dtype=np.float32)


# ─── Isolated Six-Channel Decoder ─────────────────────────────────────────────

class SixChannelCompetitiveDecoder(nn.Module):
    """
    Strictly 6-channel external EEG interface `(B, 6, T)` + isolated Audio encoder `(B, C_aud, T)`.
    Supports `scoring_mode in {'siamese_baseline', 'competitive_a1'}`.
    """

    def __init__(
        self,
        scoring_mode: str = "competitive_a1",
        audio_bands: int = 17,
        spatial_mode: str = "raw_plus_bilateral_9ch",
        band_preset: str = "erp_alpha",
        fusion_strategy: str = "learned_weights",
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
        if scoring_mode not in ("siamese_baseline", "competitive_a1"):
            raise ValueError(f"Unsupported scoring_mode '{scoring_mode}'")
        self.scoring_mode = scoring_mode
        self.audio_bands = int(audio_bands)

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
        self.eeg_conf = nn.Sequential(
            *[CausalConformerBlock(d_model, num_heads, ffn_dim, conv_kernel=31, dropout=dropout, use_diff_attn=True) for _ in range(2)]
        )
        self.audio_enc = CausalAudioEncoder(
            in_channels=self.audio_bands, d_model=d_model, num_heads=num_heads, ffn_dim=ffn_dim, dropout=dropout, stride=2
        )
        eff_min = int(math.floor(min_lag / 2))
        eff_max = int(math.ceil(max_lag / 2))
        self.cross_attn = CausalPhysiologicalCrossAttention(
            d_model, num_heads, ffn_dim, min_lag=eff_min, max_lag=eff_max, dropout=dropout
        )
        if scoring_mode == "siamese_baseline":
            self.scoring = SiameseCrossModalScoringHead(d_model=d_model, min_lag=eff_min, max_lag=eff_max, dropout=head_dropout)
        else:
            self.scoring = CompetitiveNullCalibratedHead(d_model=d_model, min_lag=eff_min, max_lag=eff_max, dropout=head_dropout)

    def encode_eeg(self, eeg: torch.Tensor) -> torch.Tensor:
        enforce_6ch_eeg_tensor(eeg)
        h = self.feat_enc(eeg, channel_names=TARGET_CHANNELS, return_diagnostics=False)
        return self.eeg_conf(h.transpose(1, 2)).transpose(1, 2)

    def _encode_audio_checked(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim != 3 or audio.shape[1] != self.audio_bands:
            raise ValueError(f"Expected audio shape (B, {self.audio_bands}, T), got {tuple(audio.shape)}")
        return self.audio_enc(audio)

    def forward(
        self,
        eeg: torch.Tensor,
        audio_a: torch.Tensor,
        audio_b: torch.Tensor,
        audio_null: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        enforce_6ch_eeg_tensor(eeg)
        ze = self.encode_eeg(eeg)
        za = self._encode_audio_checked(audio_a)
        zb = self._encode_audio_checked(audio_b)
        he = ze.transpose(1, 2)
        zca = self.cross_attn(he, za.transpose(1, 2)).transpose(1, 2)
        zcb = self.cross_attn(he, zb.transpose(1, 2)).transpose(1, 2)

        if self.scoring_mode == "siamese_baseline":
            delta, (sa, sb) = self.scoring(zca, za, zcb, zb)
            details: Dict[str, torch.Tensor] = {"s_a": sa, "s_b": sb, "s_comp": delta}
            if audio_null is not None:
                zn = self._encode_audio_checked(audio_null)
                zcn = self.cross_attn(he, zn.transpose(1, 2)).transpose(1, 2)
                sn = self.scoring.score_stream(zcn, zn)
                details["s_null"] = sn
                details["q_couple"] = torch.maximum(sa, sb) - sn
            return delta, details

        zcn, zn = None, None
        if audio_null is not None:
            zn = self._encode_audio_checked(audio_null)
            zcn = self.cross_attn(he, zn.transpose(1, 2)).transpose(1, 2)
        delta, details = self.scoring(zca, za, zcb, zb, z_cross_null=zcn, z_audio_null=zn)
        return delta, details


# ─── Strict 6-Channel Subject Preparation & GPU Banks ─────────────────────────

def prepare_strict_6ch_subject(
    mp_file: Path,
    mapping: Dict,
    audio_idx: Dict[str, Path],
    audio_lens: Dict[str, int],
    car_mode: str,
    use_dc_blocker: bool,
    cache_dir: Path,
) -> Tuple[str, List[Dict]]:
    if car_mode in FORBIDDEN_SIX_CH_CAR_MODES:
        raise ValueError(f"Six-channel contract forbids car_mode='{car_mode}'.")
    sid = mp_file.stem.upper()
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Reuses existing Arm C cache bit-for-bit when present (`{sid}_none_dc1_causal64hz_v1.npz`)
    cache_path = cache_dir / f"{sid}_{car_mode}_dc{int(use_dc_blocker)}_causal64hz_v1.npz"
    if cache_path.exists():
        npz = np.load(cache_path, allow_pickle=True)
        meta = json.loads(str(npz["meta_json"]))
        out = []
        for i, m in enumerate(meta):
            eeg_arr = npz[f"eeg_{i}"]
            if eeg_arr.ndim != 2 or eeg_arr.shape[1] != 6:
                raise ValueError(f"Cached EEG for {sid} trial {i} violated 6-ch shape: {eeg_arr.shape}")
            fa, fb = m["fa"], m["fb"]
            if fa not in audio_lens or fb not in audio_lens:
                continue
            ml = min(len(eeg_arr), audio_lens[fa], audio_lens[fb])
            if ml < 5 * FS:
                continue
            out.append({"trial_index": m["trial_index"], "eeg": eeg_arr[:ml], "fa": fa, "fb": fb, "min_len": ml})
        return sid, out

    raw = load_raw_dtu_subject(mp_file)
    scalp_names = [raw.channel_names[i] for i in raw.scalp_indices]
    pre = StrictSixChannelPreprocessor(raw_fs=raw.fs_hz, target_fs=float(FS), car_mode=car_mode, use_dc_blocker=use_dc_blocker)
    norm = CausalRunningNormalizer(n_channels=6)

    trials_out, save_dict, meta = [], {}, []
    for tr in raw.trials:
        pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, sid, tr.trial_index)
        if pa is None or pb is None:
            continue
        fa, fb = pa.name.lower(), pb.name.lower()
        if fa not in audio_lens or fb not in audio_lens:
            continue
        # Select ONLY the 6 physical channels BEFORE any preprocessing
        seg_6ch_512 = extract_strict_6ch_raw(raw.eeg_scalp[tr.start_sample : tr.end_sample], scalp_names)
        y64, _ = pre.process_chunk(seg_6ch_512, state=pre.reset_state())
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


def _build_gpu_banks(subj_trials: Dict[str, List[Dict]], audio_dict: Dict[str, np.ndarray], n_aud_ch: int, device: torch.device):
    wav_names = sorted(audio_dict.keys())
    wav_id = {n: i for i, n in enumerate(wav_names)}
    max_a = max(a.shape[1] for a in audio_dict.values())
    a_np = np.zeros((len(wav_names), n_aud_ch, max_a), dtype=np.float32)
    for i, n in enumerate(wav_names):
        arr = audio_dict[n]
        if arr.shape[0] != n_aud_ch:
            raise ValueError(f"Audio '{n}' has {arr.shape[0]} channels, expected {n_aud_ch}")
        a_np[i, :, : arr.shape[1]] = arr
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
            if tr["eeg"].shape[1] != 6:
                raise ValueError(f"Subject {s} trial violated 6-ch contract: {tr['eeg'].shape}")
            e_np[gid, :ml, :] = tr["eeg"][:ml]
            indexed[s].append(
                {
                    "trial_index": tr["trial_index"],
                    "gid": gid,
                    "aid": wav_id[tr["fa"]],
                    "bid": wav_id[tr["fb"]],
                    "min_len": ml,
                    "eeg": tr["eeg"][:ml],
                    "ya": audio_dict[tr["fa"]][:, :ml],
                    "yb": audio_dict[tr["fb"]][:, :ml],
                }
            )
            gid += 1
    eeg_bank = torch.from_numpy(e_np).to(device)
    return eeg_bank, audio_bank, indexed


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
    return (
        eeg_bank[g.unsqueeze(1), t_idx].transpose(1, 2).contiguous(),
        audio_bank[a.unsqueeze(1), :, t_idx].transpose(1, 2).contiguous(),
        audio_bank[b.unsqueeze(1), :, t_idx].transpose(1, 2).contiguous(),
    )


def _gather_null_audio(audio_bank, a_ids, s_pos, ml_lens, t_off, win_smp: int, gen: torch.Generator) -> torch.Tensor:
    """
    Constructs 50/50 mix of:
      (a) >=10s circularly shifted same-trial audio (preserving speaker identity/timbre)
      (b) mismatched-trial audio from another sample in the batch.
    """
    bsz = len(a_ids)
    shift_smp = 10 * FS
    span = torch.clamp(ml_lens - win_smp + 1, min=1)
    eff_shift = torch.where(ml_lens >= 2 * shift_smp, shift_smp, torch.clamp(span // 2, min=1))
    s_shift = (s_pos + eff_shift) % span
    a_shifted = audio_bank[a_ids.unsqueeze(1), :, s_shift.unsqueeze(1) + t_off].transpose(1, 2).contiguous()

    if bsz > 1:
        a_mismatch = torch.roll(
            audio_bank[a_ids.unsqueeze(1), :, s_pos.unsqueeze(1) + t_off].transpose(1, 2).contiguous(),
            shifts=1,
            dims=0,
        )
        use_shift = torch.rand(bsz, generator=gen, device=a_ids.device) > 0.5
        return torch.where(use_shift[:, None, None], a_shifted, a_mismatch)
    return a_shifted


@torch.inference_mode()
def _eval_windows(
    model: SixChannelCompetitiveDecoder,
    eeg_bank: torch.Tensor,
    audio_bank: torch.Tensor,
    trials: List[Dict],
    win_sec: float,
    step_sec: float,
    device: torch.device,
    control_mode: str = "true",
    seed: int = 44,
    with_details: bool = False,
):
    model.eval()
    win_smp, step_smp = int(win_sec * FS), int(step_sec * FS)
    if control_mode == "mismatched_trial":
        eval_tr = apply_trial_negative_control(trials, "mismatched_trial", seed=seed + 123)
    elif control_mode == "time_shift_10s":
        eval_tr = circular_shift_trial_audio(trials, shift_samples=10 * FS)
    else:
        eval_tr = trials

    g, a, b, s, ml = _build_indices(eval_tr, win_smp, step_smp, device)
    if len(g) == 0:
        return 50.0, [], {}
    t_off = torch.arange(win_smp, device=device).unsqueeze(0)
    span = torch.clamp(ml - win_smp + 1, min=1)
    s_null_pos = (s + 10 * FS) % span

    all_d, all_sa, all_sb, all_sn, all_qc = [], [], [], [], []
    for i in range(0, len(g), 512):
        sl = slice(i, i + 512)
        bx, ba, bb = _gather(eeg_bank, audio_bank, g[sl], a[sl], b[sl], s[sl], t_off)
        if control_mode == "time_shift_10s":
            # Exact >=10s displaced contiguous speech window within valid trial span [0, ml)
            ba = audio_bank[a[sl].unsqueeze(1), :, s_null_pos[sl].unsqueeze(1) + t_off].transpose(1, 2).contiguous()
            bb = audio_bank[b[sl].unsqueeze(1), :, s_null_pos[sl].unsqueeze(1) + t_off].transpose(1, 2).contiguous()
        elif control_mode in ("zero_eeg", "shuffled_eeg_time", "swap_ab"):
            bx_np, ba_np, bb_np = apply_window_negative_control(
                bx.cpu().numpy(), ba.cpu().numpy(), bb.cpu().numpy(), control_mode, seed=seed + i
            )
            bx = torch.from_numpy(bx_np).to(device, non_blocking=True)
            ba = torch.from_numpy(ba_np).to(device, non_blocking=True)
            bb = torch.from_numpy(bb_np).to(device, non_blocking=True)

        b_null = audio_bank[a[sl].unsqueeze(1), :, s_null_pos[sl].unsqueeze(1) + t_off].transpose(1, 2).contiguous() if with_details else None
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            d, det = model(bx, ba, bb, audio_null=b_null)
        all_d.append(d.float().cpu().numpy())
        if with_details:
            all_sa.append(det["s_a"].float().cpu().numpy())
            all_sb.append(det["s_b"].float().cpu().numpy())
            all_sn.append(det["s_null"].float().cpu().numpy())
            all_qc.append(det["q_couple"].float().cpu().numpy())

    flat = np.concatenate(all_d)
    acc = float(np.mean(np.where(np.abs(flat) < 1e-6, 0.5, (flat > 0.0).astype(float)))) * 100.0
    per_tr, off = [], 0
    for tr in eval_tr:
        nw = max(0, (tr["min_len"] - win_smp) // step_smp + 1)
        per_tr.append(flat[off : off + nw])
        off += nw

    extra = {}
    if with_details:
        extra = {
            "delta": flat.astype(np.float32),
            "s_a": np.concatenate(all_sa).astype(np.float32),
            "s_b": np.concatenate(all_sb).astype(np.float32),
            "s_null": np.concatenate(all_sn).astype(np.float32),
            "q_couple": np.concatenate(all_qc).astype(np.float32),
        }
    return acc, per_tr, extra


def _mode_spec(mode: str) -> Tuple[str, str, int]:
    if mode == "baseline_armC":
        return "siamese_baseline", "frozen_17ch", 17
    if mode == "a1_competitive":
        return "competitive_a1", "frozen_17ch", 17
    if mode == "a2_env9":
        return "competitive_a1", "env9", 9
    if mode == "a2_ref17":
        return "competitive_a1", "ref17", 17
    if mode == "a2_event20":
        return "competitive_a1", "event20", 20
    raise ValueError(f"Unsupported mode '{mode}'. Choose from {VALID_MODES}.")


def run_fold(te_sid, fi, all_subjects, eeg_bank, audio_bank, idx_map, args, device, out_dir: Path) -> Dict:
    fold_json = out_dir / f"fold_{te_sid}.json"
    logit_npz = out_dir / f"logits_{te_sid}.npz"
    ckpt_pt = out_dir / f"checkpoint_{te_sid}.pt"
    if args.resume and fold_json.exists() and logit_npz.exists():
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
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    tr_trials, va_trials = [], []
    for s in tr_sids:
        for idx, tr in enumerate(idx_map[s]):
            (va_trials if idx % 10 == 0 else tr_trials).append(tr)
    if args.train_label_perm:
        tr_trials = apply_trial_negative_control(tr_trials, "label_perm", seed=seed, is_training_split=True)

    win_smp = 5 * FS
    hop_smp = int(args.hop_sec * FS)
    g_tr, a_tr, b_tr, s_tr, ml_tr = _build_indices(tr_trials, win_smp, hop_smp, device)
    g_va, a_va, b_va, s_va, ml_va = _build_indices(va_trials, win_smp, hop_smp, device)
    t_off = torch.arange(win_smp, device=device).unsqueeze(0)

    scoring_mode, _, n_aud_ch = _mode_spec(args.mode)
    model = SixChannelCompetitiveDecoder(
        scoring_mode=scoring_mode,
        audio_bands=n_aud_ch,
        spatial_mode=args.spatial_mode,
        band_preset=args.band_preset,
        fusion_strategy=args.fusion_strategy,
    ).to(device)

    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1e-5)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    gen = torch.Generator(device=device).manual_seed(seed)
    gen_null = torch.Generator(device=device).manual_seed(seed + 7919)

    best_va, best_loss, best_w, no_imp = -1.0, float("inf"), deepcopy(model.state_dict()), 0
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(g_tr), generator=gen, device=device)
        for b0 in range(0, len(g_tr), args.batch_size):
            sel = perm[b0 : b0 + args.batch_size]
            bx, bya, byb = _gather(eeg_bank, audio_bank, g_tr[sel], a_tr[sel], b_tr[sel], s_tr[sel], t_off)
            swap = torch.rand(bx.size(0), generator=gen, device=device) > 0.5
            c1 = torch.where(swap[:, None, None], byb, bya)
            c2 = torch.where(swap[:, None, None], bya, byb)
            tsign = torch.where(swap, -1.0, 1.0)

            opt.zero_grad(set_to_none=True)
            if scoring_mode == "siamese_baseline":
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    delta, _ = model(bx, c1, c2)
                    p_c = torch.sigmoid((tsign * delta) / 0.5)
                    fw = torch.clamp(1.0 - p_c, min=0.15, max=1.0)
                    loss = (fw * 0.5 * F.softplus((0.35 - tsign * delta) / 0.5)).mean()
            else:
                b_null = _gather_null_audio(audio_bank, a_tr[sel], s_tr[sel], ml_tr[sel], t_off, win_smp, gen_null)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    s_comp, det = model(bx, c1, c2, audio_null=b_null)
                    loss, _ = compute_competitive_null_loss(
                        s_comp=s_comp,
                        s_c1=det["s_a"],
                        s_c2=det["s_b"],
                        s_null=det["s_null"],
                        target_sign=tsign,
                    )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        va_l, va_c, n_va = torch.zeros((), device=device), torch.zeros((), dtype=torch.long, device=device), 0
        with torch.inference_mode():
            for b0 in range(0, len(g_va), args.batch_size):
                sl = slice(b0, b0 + args.batch_size)
                bx, bya, byb = _gather(eeg_bank, audio_bank, g_va[sl], a_va[sl], b_va[sl], s_va[sl], t_off)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    d, _ = model(bx, bya, byb)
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

    model.load_state_dict(best_w)
    model.eval()
    torch.save({"state_dict": best_w, "mode": args.mode, "provenance": prov}, ckpt_pt)

    # Export training-fold validation margins (symmetric +/- pairs) for leak-free Group B calibration
    _, _, val_extra = _eval_windows(model, eeg_bank, audio_bank, va_trials, 5.0, args.hop_sec, device, "true", seed, with_details=True)
    va_alpha = np.concatenate([compute_causal_alpha_lateralization_series(tr["eeg"], win_smp=win_smp, step_smp=hop_smp) for tr in va_trials])
    val_d_pos = val_extra["delta"]
    val_delta_sym = np.concatenate([val_d_pos, -val_d_pos]).astype(np.float32)
    val_alpha_sym = np.concatenate([va_alpha, -va_alpha]).astype(np.float32)
    val_labels_sym = np.concatenate([np.ones_like(val_d_pos), -np.ones_like(val_d_pos)]).astype(np.float32)

    te_tr = idx_map[te_sid]
    t1_acc, per_tr_m, te_extra = _eval_windows(model, eeg_bank, audio_bank, te_tr, 5.0, 0.5, device, "true", seed, with_details=True)
    acc_10s, _, _ = _eval_windows(model, eeg_bank, audio_bank, te_tr, 10.0, 10.0, device, "true", seed)
    acc_20s, _, _ = _eval_windows(model, eeg_bank, audio_bank, te_tr, 20.0, 20.0, device, "true", seed)
    acc_zero, ctrl_zero_tr, _ = _eval_windows(model, eeg_bank, audio_bank, te_tr, 5.0, 5.0, device, "zero_eeg", seed)
    acc_shuf, ctrl_shuf_tr, _ = _eval_windows(model, eeg_bank, audio_bank, te_tr, 5.0, 5.0, device, "shuffled_eeg_time", seed)
    acc_swap, ctrl_swap_tr, _ = _eval_windows(model, eeg_bank, audio_bank, te_tr, 5.0, 5.0, device, "swap_ab", seed)
    acc_mm, ctrl_mm_tr, _ = _eval_windows(model, eeg_bank, audio_bank, te_tr, 5.0, 5.0, device, "mismatched_trial", seed)
    acc_shift10, ctrl_sh10_tr, _ = _eval_windows(model, eeg_bank, audio_bank, te_tr, 5.0, 5.0, device, "time_shift_10s", seed)

    leaky_seqs = []
    for m_seq in per_tr_m:
        ls, rm = np.zeros_like(m_seq), 0.0
        for k, v in enumerate(m_seq):
            rm = 0.90 * rm + v
            ls[k] = rm
        leaky_seqs.append(ls)
    gt = np.repeat("A", sum(len(m) for m in per_tr_m))
    leaky_acc = calculate_selective_metrics(np.where(np.concatenate(leaky_seqs) >= 0, "A", "B"), gt)["selective_accuracy"] * 100.0

    sq_mon = SignalQualityMonitor()
    decs_all, gains_all, fsws, sq_flags, trial_id_seq = [], [], [], [], []
    te_alpha_list = []
    for tr, m_seq in zip(te_tr, per_tr_m):
        gate = StickyHysteresisGate(
            alpha=0.85, threshold_switch=0.20, threshold_maintain=0.08, n_confirm=2, deadband_timeout_steps=24, temperature=1.0
        )
        ds, gs = [], []
        for idx_w, v in enumerate(m_seq):
            s0 = idx_w * int(0.5 * FS)
            sq = sq_mon.check_eeg_window(tr["eeg"][s0 : s0 + win_smp])
            sq_flags.append(bool(sq["is_valid"]))
            trial_id_seq.append(int(tr["trial_index"]))
            out_g = gate.update(float(v), is_artifact=not sq["is_valid"])
            ds.append(out_g["decision"])
            gs.append(out_g["gain_a"])
        decs_all.append(np.array(ds))
        gains_all.append(np.array(gs))
        fsws.append(compute_temporal_stability_metrics(np.array(ds), np.repeat("A", len(ds)), 0.5)["false_switches_per_minute"])
        te_alpha_list.append(compute_causal_alpha_lateralization_series(tr["eeg"], win_smp=win_smp, step_smp=int(0.5 * FS)))

    m_st = calculate_selective_metrics(np.concatenate(decs_all), gt)
    sticky_acc = m_st["selective_accuracy"] * 100.0 if m_st["accepted_count"] > 0 else t1_acc
    sticky_cov = float(np.mean(np.concatenate(gains_all) >= 0.80) * 100.0)

    np.savez_compressed(
        logit_npz,
        trial_ids=np.asarray(trial_id_seq, dtype=np.int32),
        delta=te_extra["delta"],
        s_a=te_extra["s_a"],
        s_b=te_extra["s_b"],
        s_null=te_extra["s_null"],
        q_couple=te_extra["q_couple"],
        alpha_lat=np.concatenate(te_alpha_list).astype(np.float32),
        sq_valid=np.asarray(sq_flags, dtype=bool),
        val_delta=val_delta_sym,
        val_alpha_lat=val_alpha_sym,
        val_labels=val_labels_sym,
        ctrl_zero_delta=np.concatenate(ctrl_zero_tr).astype(np.float32),
        ctrl_shuf_delta=np.concatenate(ctrl_shuf_tr).astype(np.float32),
        ctrl_swap_delta=np.concatenate(ctrl_swap_tr).astype(np.float32),
        ctrl_mm_delta=np.concatenate(ctrl_mm_tr).astype(np.float32),
        ctrl_shift10s_delta=np.concatenate(ctrl_sh10_tr).astype(np.float32),
    )

    res = {
        "subject": te_sid,
        "mode": args.mode,
        "provenance": prov,
        "best_val_acc": round(best_va, 2),
        "tier1_zero_shot_5s": round(t1_acc, 2),
        "leaky_5s": round(leaky_acc, 2),
        "sticky_5s": round(sticky_acc, 2),
        "sticky_cov": round(sticky_cov, 2),
        "sticky_fsw": round(float(np.mean(fsws)), 2),
        "acc_10s": round(acc_10s, 2),
        "acc_20s": round(acc_20s, 2),
        "ctrl_zero_eeg": round(acc_zero, 2),
        "ctrl_shuf_eeg": round(acc_shuf, 2),
        "ctrl_swap_ab": round(acc_swap, 2),
        "ctrl_mismatched_trial": round(acc_mm, 2),
        "ctrl_time_shift_10s": round(acc_shift10, 2),
    }
    fold_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def evaluate_screening_gate(candidate_summary: Dict, baseline_summary: Dict) -> Dict:
    """
    Predeclared 4-subject screening gate (T1 primary endpoint):
      - Mean T1 gain >= +1.50 pp AND positive T1 delta on >= 3/4 subjects.
      - sticky_cov >= 55.0% and sticky_fsw <= 1.15 / min.
      - Null controls (`zero_eeg`, `shuf_eeg`, `mismatched_trial`, `time_shift_10s`) in [47.0, 53.0].
      - `swap_ab` <= 44.0%.
    """
    c_ps = candidate_summary["per_subject"]
    b_ps = baseline_summary["per_subject"]
    subjects = [s for s in c_ps if s in b_ps]
    if len(subjects) == 0:
        raise ValueError("No overlapping subjects between candidate and baseline summaries.")

    t1_deltas = {s: round(c_ps[s]["tier1_zero_shot_5s"] - b_ps[s]["tier1_zero_shot_5s"], 2) for s in subjects}
    mean_t1_delta = round(float(np.mean(list(t1_deltas.values()))), 2)
    pos_count = sum(1 for d in t1_deltas.values() if d > 0.0)
    min_pos_required = math.ceil(0.75 * len(subjects))

    cm = candidate_summary["means"]
    null_keys = ("ctrl_zero_eeg", "ctrl_shuf_eeg", "ctrl_mismatched_trial", "ctrl_time_shift_10s")
    nulls_ok = all(47.0 <= cm[k] <= 53.0 for k in null_keys) and (cm["ctrl_swap_ab"] <= 44.0)
    safety_ok = (cm["sticky_cov"] >= 55.0) and (cm["sticky_fsw"] <= 1.15)
    primary_ok = (mean_t1_delta >= 1.50) and (pos_count >= min_pos_required)

    return {
        "passed_4subj_screen_for_18subj_loso": bool(primary_ok and safety_ok and nulls_ok),
        "primary_t1_passed": bool(primary_ok),
        "safety_passed": bool(safety_ok),
        "null_controls_passed": bool(nulls_ok),
        "mean_t1_delta_pp": mean_t1_delta,
        "positive_subjects_count": pos_count,
        "required_positive_subjects": min_pos_required,
        "per_subject_t1_delta_pp": t1_deltas,
        "note": "Passing the 4-subject screen ONLY authorizes running full 18-subject LOSO; it is not proof of generalization.",
    }


def _gpu_worker(gpu_id, assigned, all_subjects, subj_trials, audio_dict, n_aud_ch, args_dict, out_dir_str, out_q):
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    args = argparse.Namespace(**args_dict)
    out_dir = Path(out_dir_str)
    eb, ab, idx_map = _build_gpu_banks(subj_trials, audio_dict, n_aud_ch, dev)
    for fi, sid in assigned:
        t0 = time.perf_counter()
        res = run_fold(sid, fi, all_subjects, eb, ab, idx_map, args, dev, out_dir)
        print(
            f"  [{args.mode} GPU{gpu_id}] {sid:<3s} ({time.perf_counter()-t0:.1f}s) | "
            f"T1={res['tier1_zero_shot_5s']:.1f}% | Sticky={res['sticky_5s']:.1f}% (cov={res['sticky_cov']:.1f}%) | "
            f"MM={res['ctrl_mismatched_trial']:.1f}% | Sh10={res['ctrl_time_shift_10s']:.1f}%"
        )
        out_q.put((sid, res))


def main():
    parser = argparse.ArgumentParser(description="Isolated 6-Ch Group A LOSO Runner & Group B OOF Logit Exporter")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--mode", type=str, required=True, choices=VALID_MODES)
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--cache-root", type=Path, default=OUTPUT_ROOT / "shared_causal_caches")
    parser.add_argument("--car-mode", type=str, default="none", choices=("none", "6ch_car", "hemisphere_car"))
    parser.add_argument("--no-dc-blocker", action="store_false", dest="use_dc_blocker", default=True)
    parser.add_argument("--spatial-mode", type=str, default="raw_plus_bilateral_9ch")
    parser.add_argument("--band-preset", type=str, default="erp_alpha")
    parser.add_argument("--fusion-strategy", type=str, default="learned_weights")
    parser.add_argument("--checkpoint-path", type=str, default=None)
    parser.add_argument("--paired-baseline-dir", type=Path, default=None)
    parser.add_argument("--folds", type=str, default="S15,S11,S16,S17")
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

    validate_strict_loso_config(checkpoint_path=args.checkpoint_path, base_seed=args.seed, fold_idx=0)
    if args.car_mode in FORBIDDEN_SIX_CH_CAR_MODES:
        raise ValueError(f"Six-channel contract forbids car_mode='{args.car_mode}'.")

    out_dir = args.output_root / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    eeg_files = discover_dtu_subjects(args.eeg_root)
    mapping = load_audio_mapping(args.mapping_path)
    audio_idx = index_audio_files(args.audio_root)
    needed_wavs = sorted(
        {p for mp_f in eeg_files for t in range(60) for p in resolve_trial_audio_pair(mapping, audio_idx, mp_f.stem.upper(), t)[:2] if p is not None},
        key=lambda x: x.name.lower(),
    )

    _, audio_tag, n_aud_ch = _mode_spec(args.mode)
    n_jobs = min(4, os.cpu_count() or 2)
    if audio_tag == "frozen_17ch":
        audio_dict = precompute_causal_audio_cache(needed_wavs, args.cache_root / "gammatone_causal_17ch", n_jobs=n_jobs)
    else:
        audio_dict = precompute_a2_audio_cache(needed_wavs, args.cache_root / f"audio_strict_{audio_tag}", mode=audio_tag, target_fs=FS, n_jobs=n_jobs)
    audio_lens = {k: v.shape[1] for k, v in audio_dict.items()}

    subj_trials = dict(
        Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(prepare_strict_6ch_subject)(
                mp_f, mapping, audio_idx, audio_lens, args.car_mode, args.use_dc_blocker, args.cache_root / "eeg_causal_64hz"
            )
            for mp_f in eeg_files
        )
    )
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
        procs = [
            ctx.Process(
                target=_gpu_worker,
                args=(w, indexed_targets[w::n_workers], all_subjects, subj_trials, audio_dict, n_aud_ch, args_dict, str(out_dir), q),
            )
            for w in range(n_workers)
        ]
        for p in procs:
            p.start()
        for _ in indexed_targets:
            sid, r = q.get()
            all_res[sid] = r
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker exited with {p.exitcode}")
    else:
        q = queue.SimpleQueue()
        _gpu_worker(0, indexed_targets, all_subjects, subj_trials, audio_dict, n_aud_ch, args_dict, str(out_dir), q)
        for _ in indexed_targets:
            sid, r = q.get()
            all_res[sid] = r

    ordered = {s: all_res[s] for s in targets}
    keys = [k for k, v in next(iter(ordered.values())).items() if isinstance(v, (int, float))]
    means = {k: round(float(np.mean([v[k] for v in ordered.values()])), 2) for k in keys}
    summary = {"exp_name": args.exp_name, "mode": args.mode, "config": args_dict, "means": means, "per_subject": ordered}

    if args.paired_baseline_dir is not None:
        base_sum_path = Path(args.paired_baseline_dir) / "summary.json"
        if base_sum_path.exists():
            base_sum = json.loads(base_sum_path.read_text(encoding="utf-8"))
            summary["screening_gate"] = evaluate_screening_gate(summary, base_sum)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame.from_dict(ordered, orient="index").to_csv(out_dir / "per_subject.csv")
    print(f"\n=== {args.exp_name} ({args.mode}) MEANS ===")
    print(json.dumps(means, indent=2))
    if "screening_gate" in summary:
        print("\n=== PREDECLARED SCREENING GATE ===")
        print(json.dumps(summary["screening_gate"], indent=2))


if __name__ == "__main__":
    main()
