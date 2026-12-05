"""Lightweight unit tests verifying Experiment 46 optimization equivalence (CPU, synthetic data)."""

import argparse
from pathlib import Path
import sys
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.multiband_catcn import MultiBandCATCNDecoder
from src.training.neuroconformer_pipeline import (
    _build_bank_indices,
    _gather_from_bank,
    evaluate_windows,
    train_and_evaluate_split,
)


def test_batched_evaluate_windows_matches_naive():
    torch.manual_seed(44)
    model = MultiBandCATCNDecoder(
        eeg_channels=16, audio_bands=17, hidden_dim=64,
        min_lag_samples=-2, max_lag_samples=18, head_type="linear",
        dropout=0.25, head_dropout=0.35, use_sinc=True, arch="conformer", subsample_stride=2,
    ).eval()
    rng = np.random.default_rng(7)
    eeg_list = [rng.standard_normal((640, 16)).astype(np.float32) for _ in range(3)]
    ya_list = [rng.standard_normal((17, 640)).astype(np.float32) for _ in range(3)]
    yb_list = [rng.standard_normal((17, 640)).astype(np.float32) for _ in range(3)]

    for mode in ("true", "zero_eeg", "shuffled_eeg_time", "swap_ab"):
        acc_b1, n1 = evaluate_windows(model, eeg_list, ya_list, yb_list, 320, torch.device("cpu"), control_mode=mode, seed=44, batch_size=1)
        acc_b4, n4 = evaluate_windows(model, eeg_list, ya_list, yb_list, 320, torch.device("cpu"), control_mode=mode, seed=44, batch_size=4)
        assert n1 == n4 == 6
        assert abs(acc_b1 - acc_b4) < 1e-6, f"Mismatch for {mode}: {acc_b1} vs {acc_b4}"


def test_gpu_bank_pipeline_runs_and_profiles():
    rng = np.random.default_rng(11)
    eeg_bank = torch.from_numpy(rng.standard_normal((4, 640, 16)).astype(np.float32))
    audio_bank = torch.from_numpy(rng.standard_normal((4, 17, 640)).astype(np.float32))
    trials = [{"gid": i, "aid": i, "bid": (i + 1) % 4, "min_len": 640} for i in range(4)]

    g, a, b, s = _build_bank_indices(trials[:2], 320, 128, torch.device("cpu"))
    assert len(g) == 6
    bx, bya, byb = _gather_from_bank(eeg_bank, audio_bank, g, a, b, s, torch.arange(320).unsqueeze(0))
    assert bx.shape == (6, 16, 320)
    assert bya.shape == (6, 17, 320)
    assert byb.shape == (6, 17, 320)

    args = argparse.Namespace(
        hidden_dim=64, min_lag_samples=-2, max_lag_samples=18, head_type="linear",
        dropout=0.25, head_dropout=0.35, use_sinc=True, arch="conformer", subsample_stride=2,
        checkpoint_path=None, eval_only=False, batch_size=4, epochs=1, patience=1,
        lr=1.2e-4, weight_decay=5e-2, seed=44, subband_mask_prob=0.3, time_mask_prob=0.25,
        channel_mask_prob=0.25, loss_temp=0.5, margin=0.35, window_sec=5.0, hop_sec=2.0,
        gate_step_sec=0.5, adapt=False, calib_epochs=1, calib_lr=1e-3, deep_adapt_lr=5e-4,
        l2_identity=0.05, deep_adapt=False, spatial_weight=0.0, leaky_gamma=0.90,
        gate_alpha=0.85, gate_switch=0.20, gate_maintain=0.08,
    )
    te_eeg = [rng.standard_normal((640, 16)).astype(np.float32)]
    te_ya = [rng.standard_normal((17, 640)).astype(np.float32)]
    te_yb = [rng.standard_normal((17, 640)).astype(np.float32)]
    empty = np.empty((0,))
    summary, _ = train_and_evaluate_split(
        empty, empty, empty, empty, empty, empty, empty, empty,
        {"S1": (te_eeg, te_ya, te_yb, [1.0], [], [], [], [])},
        args, torch.device("cpu"),
        gpu_bank_bundle={
            "eeg_bank": eeg_bank, "audio_bank": audio_bank,
            "tr_trials": trials[:2], "va_trials": trials[2:3],
            "win_smp": 320, "hop_smp": 128,
        },
    )
    assert "profile_timings" in summary
    assert summary["profile_timings"]["n_train_windows"] == 6
    assert summary["profile_timings"]["epochs_run"] == 1
