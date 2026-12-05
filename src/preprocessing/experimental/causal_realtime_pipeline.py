"""
Isolated Real-Time Strictly Causal EEG Preprocessing & Streaming Normalization Pipeline (Phase 2).

Zero future-sample dependence:
  - NO sosfiltfilt / filtfilt
  - NO full-trial z-scoring
  - NO full-recording OLS EOG regression
  - Stateful causal SOS filtering via scipy.signal.sosfilt + persistent zi/zf buffers
  - Optional causal 0.5 Hz 1st-order Butterworth DC blocker (fixes P2-01 without distorting >=1 Hz ERP)
  - Causal running / frozen-calibration normalizer (Welford / EMA)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
from scipy import signal

from configs.montage_config import TARGET_CHANNELS
from src.preprocessing.experimental.car_config import apply_car_mode


@dataclass
class CausalPreprocState:
    zi_notch: Optional[np.ndarray]
    zi_aa: Optional[np.ndarray]
    zi_dc: Optional[np.ndarray]
    decim_offset: int = 0


class CausalBaselineRemover:
    """Strictly causal 0.5 Hz 1st-order Butterworth high-pass DC/drift blocker (fs=64 Hz)."""

    def __init__(self, cutoff_hz: float = 0.5, fs: float = 64.0, order: int = 1, n_channels: int = 6):
        self.cutoff_hz = float(cutoff_hz)
        self.fs = float(fs)
        self.order = int(order)
        self.n_channels = int(n_channels)
        self.sos = signal.butter(self.order, self.cutoff_hz, btype="high", fs=self.fs, output="sos")
        self.base_zi = signal.sosfilt_zi(self.sos)

    def init_state(self, first_sample: Optional[np.ndarray] = None) -> np.ndarray:
        if first_sample is None:
            return np.zeros((self.sos.shape[0], 2, self.n_channels), dtype=np.float64)
        return self.base_zi[:, :, np.newaxis] * np.asarray(first_sample, dtype=np.float64).reshape(1, 1, self.n_channels)

    def filter_chunk(self, x_chunk: np.ndarray, state: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        if x_chunk.ndim != 2 or x_chunk.shape[1] != self.n_channels:
            raise ValueError(f"Expected (T, {self.n_channels}), got {x_chunk.shape}")
        if len(x_chunk) == 0:
            return x_chunk.astype(np.float32), (self.init_state() if state is None else state)
        zi = self.init_state(x_chunk[0]) if state is None else state
        y, zf = signal.sosfilt(self.sos, x_chunk.astype(np.float64), axis=0, zi=zi)
        return y.astype(np.float32), zf


class CausalRunningNormalizer:
    """
    Strictly causal per-channel streaming normalizer using Welford's online algorithm
    (never accesses future samples; supports freezing stats after calibration).
    """

    def __init__(self, n_channels: int = 6, eps: float = 1e-6, freeze: bool = False):
        self.n_channels = int(n_channels)
        self.eps = float(eps)
        self.freeze = bool(freeze)
        self.count: int = 0
        self.mean = np.zeros(self.n_channels, dtype=np.float64)
        self.m2 = np.zeros(self.n_channels, dtype=np.float64)

    def reset(self) -> None:
        self.count = 0
        self.mean.fill(0.0)
        self.m2.fill(0.0)

    def step_chunk(self, x_chunk: np.ndarray) -> np.ndarray:
        if x_chunk.ndim != 2 or x_chunk.shape[1] != self.n_channels:
            raise ValueError(f"Expected (T, {self.n_channels}), got {x_chunk.shape}")
        out = np.empty_like(x_chunk, dtype=np.float32)
        for t in range(x_chunk.shape[0]):
            v = x_chunk[t].astype(np.float64)
            if not self.freeze:
                self.count += 1
                delta = v - self.mean
                self.mean += delta / self.count
                delta2 = v - self.mean
                self.m2 += delta * delta2
            std = np.sqrt(self.m2 / max(1, self.count - 1)) if self.count > 1 else np.ones(self.n_channels)
            out[t] = ((v - self.mean) / (std + self.eps)).astype(np.float32)
        return out


class CausalStreamingPreprocessor6Ch:
    """
    Real-time strictly causal preprocessor:
      Raw (512 Hz or 64 Hz) -> CAR -> causal 50 Hz notch -> causal 24 Hz AA + decimation -> causal 0.5 Hz DC blocker.
    Maintains full state across chunks; chunked output matches continuous output identically.
    """

    def __init__(
        self,
        raw_fs: float = 512.0,
        target_fs: float = 64.0,
        car_mode: str = "6ch_car",
        use_dc_blocker: bool = True,
        notch_freq: float = 50.0,
        notch_q: float = 30.0,
        anti_alias_hz: float = 24.0,
    ):
        if raw_fs % target_fs != 0:
            raise ValueError(f"Integer decimation required for exact causal streaming, got {raw_fs} -> {target_fs}")
        self.raw_fs = float(raw_fs)
        self.target_fs = float(target_fs)
        self.decim = int(round(raw_fs / target_fs))
        self.car_mode = car_mode
        self.use_dc_blocker = bool(use_dc_blocker)

        if self.decim > 1:
            b_n, a_n = signal.iirnotch(notch_freq, notch_q, fs=self.raw_fs)
            self.sos_notch = signal.tf2sos(b_n, a_n)
            self.sos_aa = signal.butter(8, anti_alias_hz, btype="low", fs=self.raw_fs, output="sos")
        else:
            self.sos_notch = None
            self.sos_aa = None
        self.dc_blocker = CausalBaselineRemover(cutoff_hz=0.5, fs=self.target_fs, order=1, n_channels=6) if use_dc_blocker else None

    def reset_state(self) -> CausalPreprocState:
        return CausalPreprocState(zi_notch=None, zi_aa=None, zi_dc=None, decim_offset=0)

    def process_chunk(
        self,
        eeg_chunk: np.ndarray,
        scalp_channel_names: Sequence[str],
        state: Optional[CausalPreprocState] = None,
    ) -> Tuple[np.ndarray, CausalPreprocState]:
        if state is None:
            state = self.reset_state()

        # Instantaneous spatial CAR (zero future dependence)
        x6 = apply_car_mode(eeg_chunk, mode=self.car_mode, scalp_channel_names=scalp_channel_names).astype(np.float64)
        if len(x6) == 0:
            return np.empty((0, 6), dtype=np.float32), state

        if self.decim > 1:
            zi_n = (signal.sosfilt_zi(self.sos_notch)[:, :, None] * x6[0:1, :]
                    if state.zi_notch is None else state.zi_notch)
            x6, zf_n = signal.sosfilt(self.sos_notch, x6, axis=0, zi=zi_n)

            zi_a = (signal.sosfilt_zi(self.sos_aa)[:, :, None] * x6[0:1, :]
                    if state.zi_aa is None else state.zi_aa)
            x_aa, zf_a = signal.sosfilt(self.sos_aa, x6, axis=0, zi=zi_a)

            start_off = state.decim_offset
            x64 = x_aa[start_off::self.decim, :]
            next_off = (self.decim - ((len(x_aa) - start_off) % self.decim)) % self.decim
        else:
            zf_n, zf_a, next_off = None, None, 0
            x64 = x6

        if self.dc_blocker is not None and len(x64) > 0:
            y64, zf_dc = self.dc_blocker.filter_chunk(x64, state=state.zi_dc)
        else:
            y64 = x64.astype(np.float32)
            zf_dc = state.zi_dc

        return y64, CausalPreprocState(zi_notch=zf_n, zi_aa=zf_a, zi_dc=zf_dc, decim_offset=next_off)
