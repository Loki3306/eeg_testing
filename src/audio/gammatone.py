"""Cochlear 8-Band ERB Gammatone + Broadband + Causal Onset Feature Extractor (matches DTU 17-ch audio)."""

import math
from pathlib import Path
from typing import Dict
import numpy as np
from scipy import signal
from scipy.io import wavfile


def _erb_space(low_freq: float, high_freq: float, num_bands: int) -> np.ndarray:
    erb_low = 21.4 * np.log10(4.37 * low_freq / 1000.0 + 1.0)
    erb_high = 21.4 * np.log10(4.37 * high_freq / 1000.0 + 1.0)
    erb_pts = np.linspace(erb_low, erb_high, num_bands)
    return (10.0 ** (erb_pts / 21.4) - 1.0) / 4.37 * 1000.0


def extract_gammatone_8band(
    wav_path: Path,
    num_bands: int = 8,
    low_freq: float = 100.0,
    high_freq: float = 7500.0,
    target_fs: int = 64,
    compression: float = 0.6,
) -> np.ndarray:
    """Extracts 8-band ERB Gammatone envelopes at 64 Hz matching DTU extract_gammatone_envelopes.py."""
    fs, data = wavfile.read(str(wav_path))
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    audio = data.astype(np.float64)

    hf = min(high_freq, fs / 2.0 - 1.0)
    cfs = _erb_space(low_freq, hf, num_bands)
    b_lp, a_lp = signal.butter(3, 8.0 / (fs / 2.0), btype="low")
    g = math.gcd(target_fs, fs)
    up, down = target_fs // g, fs // g

    bands = []
    for cf in cfs:
        b_gt, a_gt = signal.gammatone(cf, "fir", fs=fs)
        filt = signal.lfilter(b_gt, a_gt, audio)
        comp = np.abs(filt) ** compression
        env = signal.filtfilt(b_lp, a_lp, comp)
        bands.append(signal.resample_poly(env, up, down))
    return np.vstack(bands).astype(np.float32)  # (8, T)


def extract_17ch_speech_features(env_8: np.ndarray, audio_lowpass_hz: float = 8.0, fs: float = 64.0) -> np.ndarray:
    """
    Applies causal 8 Hz lowpass + z-score to 8 Gammatone bands, computes 8 half-wave rectified
    acoustic onsets, and prepends Channel 0 broadband envelope -> (17, T).
    """
    sos = signal.butter(2, audio_lowpass_hz / (fs / 2.0), btype="low", output="sos")
    ya_c = signal.sosfilt(sos, env_8, axis=-1).astype(np.float32)
    ya_c = (ya_c - ya_c.mean(axis=-1, keepdims=True)) / (ya_c.std(axis=-1, keepdims=True) + 1e-12)

    onset = np.maximum(0.0, np.diff(ya_c, prepend=ya_c[:, :1], axis=-1))
    onset = (onset - onset.mean(axis=-1, keepdims=True)) / (onset.std(axis=-1, keepdims=True) + 1e-12)

    bb = np.mean(ya_c, axis=0, keepdims=True)
    return np.concatenate([bb, ya_c, onset], axis=0).astype(np.float32)


def extract_broadband_envelope(env_8: np.ndarray, audio_lowpass_hz: float = 8.0, fs: float = 64.0) -> np.ndarray:
    """1D broadband speech envelope at 64 Hz for classical Stage A Ridge Regression."""
    bb = np.mean(env_8, axis=0).astype(np.float64)
    sos = signal.butter(4, audio_lowpass_hz / (fs / 2.0), btype="low", output="sos")
    bb_lp = signal.sosfilt(sos, bb)
    bb_lp = (bb_lp - np.mean(bb_lp)) / (np.std(bb_lp) + 1e-12)
    return bb_lp.astype(np.float32)
