"""
Strictly Causal Audio Feature Extraction for Group A2 (Audio Pathway Only).

Guarantees:
  - Strictly separate from the 6-channel EEG pathway.
  - Zero centered windows, zero filtfilt/sosfiltfilt, zero symmetric polyphase resample_poly lookahead.
  - Zero full-trial normalization and zero cross-trial state leakage (fresh CausalRunningNormalizer per file).
  - Exact channel ordering:
      0      : bb_env              (broadband mean envelope)
      1..8   : erb_env_0..7        (8 ERB subband envelopes, low -> high CF)
      9..16  : erb_onset_0..7      (8 half-wave rectified subband 1st-diff onsets)
      17     : spectral_flux_l2    (L2 multi-band positive spectral flux)
      18     : bb_onset            (half-wave rectified broadband onset)
      19     : syllabic_mod_2_8hz  (causal 2-8 Hz Butterworth bandpass on bb_env)
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from joblib import Parallel, delayed
from scipy import signal
from scipy.io import wavfile

from src.audio.gammatone import _erb_space
from src.preprocessing.experimental.causal_realtime_pipeline import CausalRunningNormalizer

CHANNEL_NAMES_20CH: Tuple[str, ...] = (
    "bb_env",
    "erb_env_0",
    "erb_env_1",
    "erb_env_2",
    "erb_env_3",
    "erb_env_4",
    "erb_env_5",
    "erb_env_6",
    "erb_env_7",
    "erb_onset_0",
    "erb_onset_1",
    "erb_onset_2",
    "erb_onset_3",
    "erb_onset_4",
    "erb_onset_5",
    "erb_onset_6",
    "erb_onset_7",
    "spectral_flux_l2",
    "bb_onset",
    "syllabic_mod_2_8hz",
)

AUDIO_MODE_CHANNELS: Dict[str, int] = {
    "env9": 9,
    "ref17": 17,
    "event20": 20,
}


def get_audio_channel_names(mode: str) -> Tuple[str, ...]:
    if mode not in AUDIO_MODE_CHANNELS:
        raise ValueError(f"Unsupported audio mode '{mode}'. Expected one of {tuple(AUDIO_MODE_CHANNELS)}.")
    return CHANNEL_NAMES_20CH[: AUDIO_MODE_CHANNELS[mode]]


def extract_strictly_causal_audio_features_array(
    waveform: np.ndarray,
    fs: int,
    target_fs: int = 64,
    mode: str = "event20",
    normalize: bool = True,
) -> np.ndarray:
    """
    Extracts strictly causal audio features of shape (C_aud, T_64) from a 1D/2D waveform.
    At every output index k, output[:, k] depends ONLY on waveform[0 : floor(k * fs / target_fs) + 1].
    """
    if mode not in AUDIO_MODE_CHANNELS:
        raise ValueError(f"Unsupported audio mode '{mode}'. Expected one of {tuple(AUDIO_MODE_CHANNELS)}.")
    if fs <= 0 or target_fs <= 0:
        raise ValueError(f"Sampling rates must be positive, got fs={fs}, target_fs={target_fs}")

    data = np.asarray(waveform)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    audio = data.astype(np.float64)
    n_raw = len(audio)
    if n_raw == 0:
        return np.zeros((AUDIO_MODE_CHANNELS[mode], 0), dtype=np.float32)

    # Exact arrived sample indices n_k = floor(k * fs / target_fs) <= n_raw - 1 (0 future lookahead)
    n_out = int(np.floor((n_raw - 1) * target_fs / float(fs))) + 1
    sample_idx = np.floor(np.arange(n_out, dtype=np.float64) * (float(fs) / float(target_fs))).astype(np.int64)

    cfs = _erb_space(100.0, min(7500.0, fs / 2.0 - 1.0), 8)
    sos_lp8_raw = signal.butter(3, 8.0 / (fs / 2.0), btype="low", output="sos")
    sos_lp8_64 = signal.butter(2, 8.0 / (target_fs / 2.0), btype="low", output="sos")

    erb_64 = np.zeros((8, n_out), dtype=np.float64)
    for b_idx, cf in enumerate(cfs):
        b_gt, a_gt = signal.gammatone(float(cf), "fir", fs=fs)
        filt = signal.lfilter(b_gt, a_gt, audio)
        comp = np.abs(filt) ** 0.6
        zi_raw = signal.sosfilt_zi(sos_lp8_raw) * comp[0]
        env_raw, _ = signal.sosfilt(sos_lp8_raw, comp, zi=zi_raw)
        decim = env_raw[sample_idx]
        zi_64 = signal.sosfilt_zi(sos_lp8_64) * decim[0]
        erb_64[b_idx], _ = signal.sosfilt(sos_lp8_64, decim, zi=zi_64)

    # Ch 0: broadband envelope; Ch 1..8: ERB envelopes
    bb_env = np.mean(erb_64, axis=0, keepdims=True)  # (1, T)
    if mode == "env9":
        feat = np.concatenate([bb_env, erb_64], axis=0)
    else:
        # Ch 9..16: causal half-wave rectified subband 1st-difference onsets
        erb_onset = np.maximum(0.0, np.diff(erb_64, prepend=erb_64[:, :1], axis=-1))  # (8, T)
        if mode == "ref17":
            feat = np.concatenate([bb_env, erb_64, erb_onset], axis=0)
        else:
            # Ch 17: causal L2 positive multi-band spectral flux (exact 0 on silence)
            flux_l2 = np.sqrt(np.sum(erb_onset ** 2, axis=0, keepdims=True) + 1e-12) - 1e-6  # (1, T)
            flux_l2 = np.maximum(0.0, flux_l2)
            # Ch 18: causal broadband envelope onset
            bb_onset = np.maximum(0.0, np.diff(bb_env, prepend=bb_env[:, :1], axis=-1))  # (1, T)
            # Ch 19: causal 2-8 Hz syllabic modulation bandpass on broadband envelope
            sos_mod = signal.butter(2, [2.0 / (target_fs / 2.0), 8.0 / (target_fs / 2.0)], btype="bandpass", output="sos")
            zi_mod = signal.sosfilt_zi(sos_mod) * bb_env[0, 0]
            mod_1d, _ = signal.sosfilt(sos_mod, bb_env[0], zi=zi_mod)
            syllabic_mod = mod_1d.reshape(1, n_out)
            feat = np.concatenate([bb_env, erb_64, erb_onset, flux_l2, bb_onset, syllabic_mod], axis=0)

    feat32 = feat.astype(np.float32)
    if not normalize:
        return feat32

    norm = CausalRunningNormalizer(n_channels=feat32.shape[0], eps=1e-6)
    norm.reset()
    return norm.step_chunk(feat32.T).T.astype(np.float32)


def extract_strictly_causal_audio_wav(wav_path: Path, target_fs: int = 64, mode: str = "event20") -> np.ndarray:
    fs, data = wavfile.read(str(wav_path))
    return extract_strictly_causal_audio_features_array(data, fs=int(fs), target_fs=target_fs, mode=mode, normalize=True)


def precompute_a2_audio_cache(
    wav_paths: List[Path],
    cache_dir: Path,
    mode: str = "event20",
    target_fs: int = 64,
    n_jobs: int = 4,
) -> Dict[str, np.ndarray]:
    if mode not in AUDIO_MODE_CHANNELS:
        raise ValueError(f"Unsupported audio mode '{mode}'.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    uniq = sorted({p.resolve(): p for p in wav_paths if p is not None}.values(), key=lambda x: x.name.lower())

    def _work(wp: Path):
        out_p = cache_dir / f"{wp.stem}_strictcausal_{mode}_{target_fs}hz_v1.npy"
        if out_p.exists():
            return wp.name.lower(), np.load(out_p)
        arr = extract_strictly_causal_audio_wav(wp, target_fs=target_fs, mode=mode)
        np.save(out_p, arr)
        return wp.name.lower(), arr

    return dict(Parallel(n_jobs=n_jobs, prefer="threads")(delayed(_work)(p) for p in uniq))
