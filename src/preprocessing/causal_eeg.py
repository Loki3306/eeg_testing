"""Raw-to-64Hz EEG Preprocessing (Supports both Causal Streaming and Zero-Phase Ridge Reference)."""

import numpy as np
from scipy import signal


class CausalEEGPreprocessor:
    """
    Causal preprocessing pipeline matching the DTU 512 Hz -> 64 Hz architecture,
    plus an optional zero-phase 8:1 anti-aliasing decimation mode for offline Ridge baselines.
    """

    def __init__(
        self,
        raw_fs: float = 512.0,
        target_fs: float = 64.0,
        notch_freq: float = 50.0,
        notch_q: float = 30.0,
        anti_alias_hz: float = 24.0,
        n_scalp_channels: int = 64,
    ):
        self.raw_fs = raw_fs
        self.target_fs = target_fs
        self.decim = int(round(raw_fs / target_fs))
        b_n, a_n = signal.iirnotch(notch_freq, notch_q, fs=raw_fs)
        self.sos_notch = signal.tf2sos(b_n, a_n)
        self.sos_aa = signal.butter(8, anti_alias_hz, btype="low", fs=raw_fs, output="sos")
        self.n_scalp = n_scalp_channels

    def preprocess_continuous_to_64hz(
        self,
        eeg_scalp: np.ndarray,
        veog: np.ndarray,
        heog: np.ndarray,
        use_car: bool = True,
        use_eog: bool = True,
        zero_phase: bool = False,
    ) -> np.ndarray:
        x = eeg_scalp.astype(np.float64)
        if zero_phase:
            x = signal.sosfiltfilt(self.sos_notch, x, axis=0)
        else:
            zi_n = signal.sosfilt_zi(self.sos_notch)[:, :, None] * x[0:1, :]
            x, _ = signal.sosfilt(self.sos_notch, x, axis=0, zi=zi_n)

        if use_car:
            x = x - np.mean(x, axis=1, keepdims=True)

        if use_eog and np.std(veog) > 1e-6 and np.std(heog) > 1e-6:
            eog = np.column_stack([veog - np.mean(veog), heog - np.mean(heog)])
            eog_notch = signal.sosfiltfilt(self.sos_notch, eog, axis=0) if zero_phase else signal.sosfilt(
                self.sos_notch, eog, axis=0, zi=signal.sosfilt_zi(self.sos_notch)[:, :, None] * eog[0:1, :]
            )[0]
            beta, _, _, _ = np.linalg.lstsq(eog_notch, x, rcond=None)
            x = x - eog_notch @ beta

        if zero_phase:
            x_aa = signal.sosfiltfilt(self.sos_aa, x, axis=0)
        else:
            zi_aa = signal.sosfilt_zi(self.sos_aa)[:, :, None] * x[0:1, :]
            x_aa, _ = signal.sosfilt(self.sos_aa, x, axis=0, zi=zi_aa)
        return x_aa[:: self.decim, :].astype(np.float32)


def extract_bandpass_causal(eeg_64: np.ndarray, low_hz: float, high_hz: float, fs: float = 64.0, order: int = 2) -> np.ndarray:
    """Causal 2nd-order Butterworth SOS bandpass."""
    sos = signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    zi = signal.sosfilt_zi(sos)[:, :, None] * eeg_64[0:1, :].astype(np.float64)
    out, _ = signal.sosfilt(sos, eeg_64.astype(np.float64), axis=0, zi=zi)
    return out.astype(np.float32)


def extract_lowpass_zerophase(eeg_64: np.ndarray, cutoff_hz: float = 8.0, fs: float = 64.0, order: int = 4) -> np.ndarray:
    """Zero-phase 4th-order Butterworth lowpass matching ISEF_Project train_ridge_loso.py."""
    sos = signal.butter(order, cutoff_hz / (fs / 2.0), btype="low", output="sos")
    return signal.sosfiltfilt(sos, eeg_64.astype(np.float64), axis=0).astype(np.float32)


def extract_bandpass_zerophase(eeg_64: np.ndarray, low_hz: float = 1.0, high_hz: float = 6.0, fs: float = 64.0, order: int = 2) -> np.ndarray:
    """Zero-phase Butterworth bandpass matching EXP-002 train_matchnet_wavlm.py."""
    sos = signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, eeg_64.astype(np.float64), axis=0).astype(np.float32)


def zscore_per_trial(x: np.ndarray, axis: int = 0) -> np.ndarray:
    return ((x - np.mean(x, axis=axis, keepdims=True)) / (np.std(x, axis=axis, keepdims=True) + 1e-12)).astype(np.float32)
