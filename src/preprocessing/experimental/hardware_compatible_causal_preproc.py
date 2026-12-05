"""
Strictly Causal Six-Channel Preprocessor Supporting Both DTU (512 Hz) and ADS1299 (250 Hz).

Fixes Gate 0 Audit Defects:
  1. Enforces 6-physical-channel selection (`FT7, T7, TP7, FT8, T8, TP8`) BEFORE any filtering,
     referencing, resampling, or quality checks. Forbids `64ch_then_select`.
  2. Explicit physical unit conversion (`V` -> `uV` via * 1e6, or `uV` -> `uV`) so quality thresholds
     have unambiguous physical meaning across BioSemi ActiveTwo and TI ADS1299.
  3. Runs `PhysicalUVQualityMonitor` on DC-blocked physical microvolts BEFORE any standardization
     (preventing Welford z-scoring from masking 1 uV open-lead disconnect noise).
  4. Supports both exact integer decimation (`512 -> 64 Hz`, bit-for-bit identical to EXP-54 Arm C)
     and drift-free stateful causal rational resampling (`250 -> 64 Hz`, 1-sample causal buffer = 4 ms,
     zero future lookahead, exact chunk equivalence).
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
from scipy import signal

from configs.montage_config import TARGET_CHANNELS, resolve_channel_indices
from src.audio.gammatone import _erb_space
from src.preprocessing.experimental.car_config import apply_car_mode
from src.preprocessing.experimental.causal_realtime_pipeline import CausalBaselineRemover

FORBIDDEN_CAR_MODES = ("64ch_then_select",)


def extract_strictly_causal_broadband_envelope(
    waveform: np.ndarray,
    fs: int,
    target_fs: int = 64,
) -> np.ndarray:
    """
    Extracts strictly causal broadband Gammatone speech envelope `(T_64,)` float32:
      - One-sided FIR Gammatone (`signal.lfilter`) across 8 ERB bands (100-7500 Hz)
      - Power-law compression |u|^0.6 + causal 3rd-order 8 Hz Butterworth `sosfilt`
      - Past-sample decimation n_k = floor(k * fs / target_fs) (0 symmetric `resample_poly` lookahead)
      - Causal 2nd-order 8 Hz Butterworth `sosfilt` at `target_fs`, averaged across the 8 ERB bands.
    """
    if fs <= 0 or target_fs <= 0:
        raise ValueError(f"Sampling rates must be > 0, got fs={fs}, target_fs={target_fs}")
    data = np.asarray(waveform)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    audio = data.astype(np.float64)
    n_raw = len(audio)
    if n_raw == 0:
        return np.zeros((0,), dtype=np.float32)

    n_out = int(np.floor((n_raw - 1) * target_fs / float(fs))) + 1
    sample_idx = np.floor(np.arange(n_out, dtype=np.float64) * (float(fs) / float(target_fs))).astype(np.int64)

    cfs = _erb_space(100.0, min(7500.0, fs / 2.0 - 1.0), 8)
    sos_lp8_raw = signal.butter(3, 8.0 / (fs / 2.0), btype="low", output="sos")
    sos_lp8_64 = signal.butter(2, 8.0 / (target_fs / 2.0), btype="low", output="sos")

    acc = np.zeros((n_out,), dtype=np.float64)
    for cf in cfs:
        b_gt, a_gt = signal.gammatone(float(cf), "fir", fs=fs)
        filt = signal.lfilter(b_gt, a_gt, audio)
        comp = np.abs(filt) ** 0.6
        zi_raw = signal.sosfilt_zi(sos_lp8_raw) * comp[0]
        env_raw, _ = signal.sosfilt(sos_lp8_raw, comp, zi=zi_raw)
        decim = env_raw[sample_idx]
        zi_64 = signal.sosfilt_zi(sos_lp8_64) * decim[0]
        band_64, _ = signal.sosfilt(sos_lp8_64, decim, zi=zi_64)
        acc += band_64
    return (acc / 8.0).astype(np.float32)


def extract_strict_6ch_physical_uv(
    eeg_2d: np.ndarray,
    channel_names: Sequence[str],
    input_unit: str = "uV",
) -> np.ndarray:
    """
    Selects ONLY `TARGET_CHANNELS = ['FT7', 'T7', 'TP7', 'FT8', 'T8', 'TP8']` prior to any
    preprocessing and converts physical amplitude strictly to microvolts (`uV`).
    """
    if input_unit not in ("uV", "V"):
        raise ValueError(f"input_unit must be 'uV' or 'V', got '{input_unit}'")
    if eeg_2d.ndim != 2:
        raise ValueError(f"Expected 2D (T, C) raw EEG array, got {eeg_2d.shape}")
    if len(channel_names) != eeg_2d.shape[1]:
        raise ValueError(f"channel_names length ({len(channel_names)}) != columns ({eeg_2d.shape[1]})")

    idx_6 = resolve_channel_indices(list(channel_names), TARGET_CHANNELS)
    raw_6 = np.asarray(eeg_2d[:, idx_6], dtype=np.float64)
    if not np.isfinite(raw_6).all():
        raise ValueError("Selected 6-channel EEG contains NaN or Inf values.")

    scale = 1e6 if input_unit == "V" else 1.0
    return (raw_6 * scale).astype(np.float32)


class PhysicalUVQualityMonitor:
    """
    Evaluates EEG window quality in physical microvolts (`uV`) AFTER causal 0.5 Hz DC removal
    and BEFORE any z-score standardization.
    """

    def __init__(
        self,
        min_variance_uv2: float = 0.25,   # < 0.5 uV RMS => flatline / shorted or open input
        max_abs_uv: float = 500.0,        # > 500 uV post-DC-block => severe movement / loose lead
    ):
        self.min_variance_uv2 = float(min_variance_uv2)
        self.max_abs_uv = float(max_abs_uv)

    def check_uv_window(self, eeg_uv: np.ndarray) -> Dict[str, object]:
        arr = np.asarray(eeg_uv, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 6:
            raise ValueError(f"Expected (T, 6) physical uV EEG window, got {arr.shape}")
        if len(arr) == 0 or not np.all(np.isfinite(arr)):
            return {"is_valid": False, "reason": "non_finite_or_empty", "bad_channels": list(range(6))}

        ch_vars = np.var(arr, axis=0)
        flat_chs = [int(i) for i in np.where(ch_vars < self.min_variance_uv2)[0]]
        if flat_chs:
            return {"is_valid": False, "reason": "flatline_low_uv_variance", "bad_channels": flat_chs}

        ch_peaks = np.max(np.abs(arr), axis=0)
        rail_chs = [int(i) for i in np.where(ch_peaks > self.max_abs_uv)[0]]
        if rail_chs:
            return {"is_valid": False, "reason": "extreme_uv_excursion", "bad_channels": rail_chs}

        return {"is_valid": True, "reason": "clean", "bad_channels": []}


@dataclass
class HardwareCausalPreprocState:
    zi_notch: Optional[np.ndarray] = None
    zi_aa: Optional[np.ndarray] = None
    zi_dc: Optional[np.ndarray] = None
    # Integer decimation state (`up == 1`)
    decim_offset: int = 0
    # Rational causal resampler state (`up > 1`)
    in_count: int = 0
    out_count: int = 0
    prev_sample: Optional[np.ndarray] = None


class StrictCausalHardwarePreprocessor:
    """
    Stateful strictly causal 6-channel preprocessor supporting both integer (`512 -> 64 Hz`)
    and rational (`250 -> 64 Hz`) streaming resampling in physical microvolts (`uV`).
    """

    def __init__(
        self,
        raw_fs: int = 512,
        target_fs: int = 64,
        car_mode: str = "none",
        use_dc_blocker: bool = True,
        notch_freq: float = 50.0,
        notch_q: float = 30.0,
        anti_alias_hz: float = 24.0,
    ):
        if car_mode in FORBIDDEN_CAR_MODES:
            raise ValueError(f"Six-channel contract forbids car_mode='{car_mode}'.")
        if raw_fs <= 0 or target_fs <= 0 or target_fs > raw_fs:
            raise ValueError(f"Require 0 < target_fs <= raw_fs, got raw_fs={raw_fs}, target_fs={target_fs}")

        self.raw_fs = int(raw_fs)
        self.target_fs = int(target_fs)
        self.car_mode = car_mode
        self.use_dc_blocker = bool(use_dc_blocker)

        g = math.gcd(self.raw_fs, self.target_fs)
        self.up = self.target_fs // g
        self.down = self.raw_fs // g

        if self.raw_fs != self.target_fs:
            b_n, a_n = signal.iirnotch(notch_freq, notch_q, fs=float(self.raw_fs))
            self.sos_notch = signal.tf2sos(b_n, a_n)
            self.sos_aa = signal.butter(8, anti_alias_hz, btype="low", fs=float(self.raw_fs), output="sos")
        else:
            self.sos_notch = None
            self.sos_aa = None

        self.dc_blocker = (
            CausalBaselineRemover(cutoff_hz=0.5, fs=float(self.target_fs), order=1, n_channels=6)
            if self.use_dc_blocker
            else None
        )

    def reset_state(self) -> HardwareCausalPreprocState:
        return HardwareCausalPreprocState()

    def process_chunk(
        self,
        eeg_6ch_uv: np.ndarray,
        state: Optional[HardwareCausalPreprocState] = None,
    ) -> Tuple[np.ndarray, HardwareCausalPreprocState]:
        if eeg_6ch_uv.ndim != 2 or eeg_6ch_uv.shape[1] != 6:
            raise ValueError(f"Expected 6-channel (T, 6) array, got {eeg_6ch_uv.shape}")
        if state is None:
            state = self.reset_state()

        x6 = apply_car_mode(eeg_6ch_uv, mode=self.car_mode, scalp_channel_names=TARGET_CHANNELS).astype(np.float64)
        if len(x6) == 0:
            return np.empty((0, 6), dtype=np.float32), state

        if self.raw_fs == self.target_fs:
            zf_n, zf_a = state.zi_notch, state.zi_aa
            x_decim = x6
            next_decim_off = 0
            in_cnt, out_cnt, prev_smp = state.in_count, state.out_count, state.prev_sample
        else:
            zi_n = (
                signal.sosfilt_zi(self.sos_notch)[:, :, None] * x6[0:1, :]
                if state.zi_notch is None
                else state.zi_notch
            )
            x_n, zf_n = signal.sosfilt(self.sos_notch, x6, axis=0, zi=zi_n)

            zi_a = (
                signal.sosfilt_zi(self.sos_aa)[:, :, None] * x_n[0:1, :]
                if state.zi_aa is None
                else state.zi_aa
            )
            x_aa, zf_a = signal.sosfilt(self.sos_aa, x_n, axis=0, zi=zi_a)

            if self.up == 1:
                # Exact integer decimation path (bit-for-bit identical to EXP-54 Arm C for 512 -> 64 Hz)
                start_off = state.decim_offset
                x_decim = x_aa[start_off :: self.down, :]
                next_decim_off = (self.down - ((len(x_aa) - start_off) % self.down)) % self.down
                in_cnt, out_cnt, prev_smp = state.in_count, state.out_count, state.prev_sample
            else:
                # Exact drift-free stateful causal rational resampling (`up > 1`, e.g., 250 -> 64 Hz)
                # Uses 1-sample causal buffer (1/raw_fs = 4 ms @ 250 Hz): interpolates convexly
                # between x[n_k - 1] and x[n_k] where n_k = (k * down) // up <= current arrived sample.
                next_decim_off = 0
                in_start = state.in_count
                in_end = in_start + len(x_aa) - 1  # inclusive global index of last sample in chunk
                prev_smp = x_aa[0].copy() if state.prev_sample is None else state.prev_sample.copy()

                k_first = state.out_count
                # Largest k such that (k * down) // up <= in_end  <=>  k * down <= (in_end + 1) * up - 1
                max_num = (in_end + 1) * self.up - 1
                k_last = max_num // self.down
                if k_last < k_first:
                    x_decim = np.empty((0, 6), dtype=np.float64)
                    out_cnt = k_first
                else:
                    ks = np.arange(k_first, k_last + 1, dtype=np.int64)
                    n_ks = (ks * self.down) // self.up
                    alphas = ((ks * self.down) % self.up).astype(np.float64)[:, None] / float(self.up)
                    local_idx = n_ks - in_start  # guaranteed in [0, len(x_aa) - 1]
                    cur_vals = x_aa[local_idx]
                    prev_vals = np.empty_like(cur_vals)
                    mask_zero = local_idx == 0
                    prev_vals[mask_zero] = prev_smp
                    prev_vals[~mask_zero] = x_aa[local_idx[~mask_zero] - 1]
                    x_decim = (1.0 - alphas) * prev_vals + alphas * cur_vals
                    out_cnt = int(k_last + 1)

                prev_smp = x_aa[-1].copy()
                in_cnt = in_start + len(x_aa)

        if self.dc_blocker is not None and len(x_decim) > 0:
            y_out, zf_dc = self.dc_blocker.filter_chunk(x_decim, state=state.zi_dc)
        else:
            y_out = x_decim.astype(np.float32)
            zf_dc = state.zi_dc

        new_state = HardwareCausalPreprocState(
            zi_notch=zf_n,
            zi_aa=zf_a,
            zi_dc=zf_dc,
            decim_offset=next_decim_off,
            in_count=in_cnt,
            out_count=out_cnt,
            prev_sample=prev_smp,
        )
        return y_out, new_state
