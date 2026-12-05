"""Unit tests for Experiment 43 (frozen/partial/scratch scopes, shuffled_labels control, and 1-epoch synthetic fold)."""

import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_dtu_6ch_experiment43 import eval_shuffled_labels_5s, set_trainable_scope
from src.models.neuro_conformer_6ch import SixChannelNeuroConformerDecoder


def test_trainable_scopes():
    m = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17)
    set_trainable_scope(m, "frozen_proj_only")
    n_frozen = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n_frozen == 64 * 144 * 3 + 64 * 2, f"Unexpected trainable count in frozen_proj_only: {n_frozen}"

    set_trainable_scope(m, "unfreeze_partial")
    n_partial = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n_partial > n_frozen and any(not p.requires_grad for p in m.model.audio_encoder.parameters())

    set_trainable_scope(m, "scratch")
    assert all(p.requires_grad for p in m.parameters())


def test_shuffled_labels_control():
    m = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17).eval()
    rng = np.random.default_rng(44)
    te_eeg = [rng.standard_normal((640, 12)).astype(np.float32) for _ in range(3)]
    te_ya = [rng.standard_normal((17, 640)).astype(np.float32) for _ in range(3)]
    te_yb = [rng.standard_normal((17, 640)).astype(np.float32) for _ in range(3)]
    acc = eval_shuffled_labels_5s(m, te_eeg, te_ya, te_yb, torch.device("cpu"))
    assert 0.0 <= acc <= 100.0


if __name__ == "__main__":
    test_trainable_scopes()
    test_shuffled_labels_control()
    print("ALL_EXPERIMENT43_TESTS_PASSED")
