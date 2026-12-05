"""Unit test for Stage A acoustic alignment & Stage B offset sweep on synthetic signals."""

import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.sweep_hardware_eeg_audio_alignment import (
    PROVISIONAL_TO_TARGET_IDX,
    acoustic_cross_correlation,
    audit_channel_quality,
    evaluate_offset_windows,
)
from src.models.neuro_conformer_6ch import SixChannelNeuroConformerDecoder


def test_acoustic_alignment_recovers_known_lag():
    rng = np.random.default_rng(44)
    src = rng.standard_normal(64 * 30).astype(np.float32)
    mic = np.zeros(64 * 40, dtype=np.float32)
    mic[64 * 5 : 64 * 35] = src + 0.1 * rng.standard_normal(len(src)).astype(np.float32)
    _, _, best_lag, peak_r, z_snr = acoustic_cross_correlation(mic, src, fs=64)
    assert abs(best_lag - 5.0) < 0.05 and peak_r > 0.7 and z_snr > 5.0


def test_channel_quality_and_offset_sweep_step():
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((2500, 6)) * 1e-4
    raw[:, 2] += 1e-3 * np.sin(2 * np.pi * 50.0 * np.arange(2500) / 250.0)  # CH3 50Hz contamination
    qa = audit_channel_quality(raw, fs=250.0)
    assert qa["CH3"]["mains_50hz_ratio"] > 0.5
    assert len(PROVISIONAL_TO_TARGET_IDX) == 6

    m = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17)
    out = evaluate_offset_windows(
        m, np.zeros((1280, 12), dtype=np.float32),
        np.zeros((17, 1280), dtype=np.float32), np.zeros((17, 1280), dtype=np.float32),
        "left", offset_sec=2.0, win_sec=5.0, device=torch.device("cpu"),
    )
    assert out["n_wins"] > 0


if __name__ == "__main__":
    test_acoustic_alignment_recovers_known_lag()
    test_channel_quality_and_offset_sweep_step()
    print("ALL_HARDWARE_SWEEP_TESTS_PASSED")
