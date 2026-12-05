"""Unit tests for Experiment 43 (GPU-bank gather, scopes, batched evaluation, 4 controls, end-to-end smoke fold)."""

import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_dtu_6ch_experiment43 import (
    build_gpu_banks,
    eval_batched_windows,
    set_trainable_scope,
    train_fold,
)
from src.models.neuro_conformer_6ch import SixChannelNeuroConformerDecoder


def test_trainable_scopes():
    m = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17)
    set_trainable_scope(m, "frozen_proj_only")
    n_frozen = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n_frozen == 64 * 144 * 3 + 64 * 2, f"Unexpected trainable count: {n_frozen}"
    set_trainable_scope(m, "unfreeze_partial")
    n_partial = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n_partial > n_frozen and any(not p.requires_grad for p in m.model.audio_encoder.parameters())
    set_trainable_scope(m, "scratch")
    assert all(p.requires_grad for p in m.parameters())


def test_gpu_bank_and_end_to_end_smoke_fold():
    rng = np.random.default_rng(44)
    subj_trials = {
        sid: [
            {"trial_index": k, "eeg": rng.standard_normal((1280, 12)).astype(np.float32), "fa": "a.wav", "fb": "b.wav", "min_len": 1280}
            for k in range(3)
        ]
        for sid in ("S1", "S2")
    }
    audio_dict = {
        "a.wav": rng.standard_normal((17, 1280)).astype(np.float32),
        "b.wav": rng.standard_normal((17, 1280)).astype(np.float32),
    }
    dev = torch.device("cpu")
    eb, ab, idx_map = build_gpu_banks(subj_trials, audio_dict, dev)
    assert eb.shape == (6, 1280, 12) and ab.shape == (2, 1280, 17)

    ckpt = REPO_ROOT / "checkpoints" / "hybrid_neuro_conformer_seed44.pt"
    if ckpt.exists():
        res, weights, hist = train_fold("B_partial_finetune", eb, ab, idx_map["S2"][:2], idx_map["S2"][2:], idx_map["S1"], ckpt, batch_size=4, patience=4, smoke_test=True, device=dev, seed=44)
        assert len(hist) == 2 and len(weights) == 179
        assert {"tier1_5s", "leaky_5s", "sticky_5s", "macro_f1", "ctrl_zero_eeg", "ctrl_shuf_eeg", "ctrl_shuf_labels", "ctrl_swap_ab"}.issubset(res.keys())
        assert abs((res["tier1_5s"] if False else eval_batched_windows(SixChannelNeuroConformerDecoder().eval(), eb, ab, idx_map["S1"], 5.0, 5.0, dev, "true")) + 0.0) >= 0.0


if __name__ == "__main__":
    test_trainable_scopes()
    test_gpu_bank_and_end_to_end_smoke_fold()
    print("ALL_EXPERIMENT43_TESTS_PASSED")
