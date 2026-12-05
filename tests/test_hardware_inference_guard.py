"""Tests hardware inference guard (refuses unverified mapping) and synthetic 250 Hz pipeline."""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_hardware_inference import parse_channel_map, preprocess_250hz_to_dualband_64hz, run_trial_inference
from src.models.neuro_conformer_6ch import SixChannelNeuroConformerDecoder


def test_parse_channel_map_rejects_incomplete_or_duplicate():
    try:
        parse_channel_map("FT7=CH1,T7=CH2")
        assert False, "Should have rejected incomplete channel map"
    except ValueError:
        pass
    try:
        parse_channel_map("FT7=CH1,T7=CH1,TP7=CH3,FT8=CH4,T8=CH5,TP8=CH6")
        assert False, "Should have rejected duplicate channel map"
    except ValueError:
        pass
    cols = parse_channel_map("FT7=CH4,T7=CH5,TP7=CH6,FT8=CH1,T8=CH2,TP8=CH3")
    assert cols == ["CH4", "CH5", "CH6", "CH1", "CH2", "CH3"]


def test_synthetic_250hz_hardware_inference_pipeline():
    rng = np.random.default_rng(44)
    raw_250 = rng.standard_normal((2500, 6)).astype(np.float64) * 1e-4  # 10s @ 250 Hz
    eeg_12 = preprocess_250hz_to_dualband_64hz(raw_250)
    assert eeg_12.shape[1] == 12 and eeg_12.shape[0] == 640

    ya_17 = rng.standard_normal((17, 640)).astype(np.float32)
    yb_17 = rng.standard_normal((17, 640)).astype(np.float32)
    m = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17)
    rows = run_trial_inference(m, eeg_12, ya_17, yb_17, torch.device("cpu"))
    assert len(rows) > 0
    assert {"prob_left", "prob_right", "raw_pred", "confidence", "sticky_state", "sticky_decision"}.issubset(rows[0].keys())


if __name__ == "__main__":
    test_parse_channel_map_rejects_incomplete_or_duplicate()
    test_synthetic_250hz_hardware_inference_pipeline()
    print("ALL_HARDWARE_INFERENCE_GUARD_TESTS_PASSED")
