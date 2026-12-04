"""
Synthetic unit-test suite for EXP-002 WavLM 2AFC evaluation, negative controls,
temporal alignment, and file-disjoint split diagnostics.
"""

import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_exp002_wavlm import (
    HistoricalWavLMMatchNet,
    build_gpu_audio_bank,
    eval_gpu_windows,
)


class DeterministicIdentityMatchModel(nn.Module):
    """Synthetic model where z_eeg = eeg[:, :4, :], z_a = audio_a[:, :4, :], z_b = audio_b[:, :4, :]."""

    def forward(self, eeg: torch.Tensor, audio_a: torch.Tensor, audio_b: torch.Tensor):
        return eeg[:, :4, :], audio_a[:, :4, :], audio_b[:, :4, :]


def _make_bank_and_trials(eeg_np: np.ndarray, a_np: np.ndarray, b_np: np.ndarray):
    dev = torch.device("cpu")
    audio_dict = {"a.wav": a_np.astype(np.float16), "b.wav": b_np.astype(np.float16)}
    audio_bank, wid = build_gpu_audio_bank(audio_dict, dev)
    eeg_bank = torch.from_numpy(eeg_np.transpose(0, 2, 1).astype(np.float32))  # (N_trials, T, C)
    trials = [
        {"gid": i, "aid": wid["a.wav"], "bid": wid["b.wav"], "min_len": eeg_np.shape[2]}
        for i in range(eeg_np.shape[0])
    ]
    return eeg_bank, audio_bank, trials, dev


def test_correct_and_reversed_score_ordering():
    rng = np.random.default_rng(0)
    sig = rng.standard_normal((2, 6, 1280)).astype(np.float32)
    a = np.zeros((2, 768, 1280), dtype=np.float32)
    b = np.zeros((2, 768, 1280), dtype=np.float32)
    a[:, :6, :] = sig
    b[:, :6, :] = -sig

    # Single-trial bank using distinct filenames
    dev = torch.device("cpu")
    audio_dict = {"a0.wav": a[0].astype(np.float16), "b0.wav": b[0].astype(np.float16)}
    audio_bank, wid = build_gpu_audio_bank(audio_dict, dev)
    eeg_bank = torch.from_numpy(sig[:1].transpose(0, 2, 1))
    trials = [{"gid": 0, "aid": wid["a0.wav"], "bid": wid["b0.wav"], "min_len": 1280}]
    trials_rev = [{"gid": 0, "aid": wid["b0.wav"], "bid": wid["a0.wav"], "min_len": 1280}]

    m = DeterministicIdentityMatchModel()
    acc_true = eval_gpu_windows(m, eeg_bank, audio_bank, trials, win_sec=10, device=dev, mode="true")
    acc_rev = eval_gpu_windows(m, eeg_bank, audio_bank, trials_rev, win_sec=10, device=dev, mode="true")
    assert acc_true == 1.0, f"Expected 1.0 for correct ordering, got {acc_true}"
    assert acc_rev == 0.0, f"Expected 0.0 for reversed ordering, got {acc_rev}"


def test_identical_candidate_scores_tie_handling():
    rng = np.random.default_rng(1)
    sig = rng.standard_normal((1, 6, 1280)).astype(np.float32)
    a = np.zeros((768, 1280), dtype=np.float32)
    a[:6, :] = sig[0]
    dev = torch.device("cpu")
    audio_dict = {"same.wav": a.astype(np.float16)}
    audio_bank, wid = build_gpu_audio_bank(audio_dict, dev)
    eeg_bank = torch.from_numpy(sig.transpose(0, 2, 1))
    trials = [{"gid": 0, "aid": wid["same.wav"], "bid": wid["same.wav"], "min_len": 1280}]

    m = DeterministicIdentityMatchModel()
    acc_tie = eval_gpu_windows(m, eeg_bank, audio_bank, trials, win_sec=10, device=dev, mode="true")
    assert acc_tie == 0.5, f"Expected 0.5 for identical candidates, got {acc_tie}"


def test_zero_eeg_behavior_and_bias_mechanism():
    rng = np.random.default_rng(2)
    T = 1280
    eeg = rng.standard_normal((1, 6, T)).astype(np.float32)
    a = rng.standard_normal((768, T)).astype(np.float16)
    b = rng.standard_normal((768, T)).astype(np.float16)

    dev = torch.device("cpu")
    audio_dict = {"a.wav": a, "b.wav": b}
    audio_bank, wid = build_gpu_audio_bank(audio_dict, dev)
    eeg_bank = torch.from_numpy(eeg.transpose(0, 2, 1))

    # Balanced A/B pairs (trial 0: A vs B, trial 1: B vs A)
    trials_bal = [
        {"gid": 0, "aid": wid["a.wav"], "bid": wid["b.wav"], "min_len": T},
        {"gid": 0, "aid": wid["b.wav"], "bid": wid["a.wav"], "min_len": T},
    ]

    torch.manual_seed(44)
    m = HistoricalWavLMMatchNet(eeg_model_type="msca", eeg_channels=6).eval()
    with torch.no_grad():
        z0 = m.eeg_encoder(torch.zeros(1, 6, 640))
    assert z0.abs().max().item() > 1e-4, "Expected HistoricalMSCAEncoder(zeros) to be nonzero due to biases"

    acc_zero_bal = eval_gpu_windows(m, eeg_bank, audio_bank, trials_bal, win_sec=10, device=dev, mode="zero_eeg")
    assert acc_zero_bal == 0.5, f"Expected 0.5 for balanced zero_eeg, got {acc_zero_bal}"


def test_shuffled_eeg_destroys_alignment_and_preserves_distribution():
    rng = np.random.default_rng(3)
    T = 6400  # 100s -> 10 windows of 10s
    # Multi-channel time-varying signal shared between EEG and audio_a, independent audio_b
    base = rng.standard_normal((6, T)).astype(np.float32)
    eeg = base[None, :, :] + 0.05 * rng.standard_normal((1, 6, T)).astype(np.float32)
    a = np.zeros((768, T), dtype=np.float32)
    b = np.zeros((768, T), dtype=np.float32)
    a[:6, :] = base
    b[:6, :] = rng.standard_normal((6, T)).astype(np.float32)

    dev = torch.device("cpu")
    audio_dict = {"a.wav": a.astype(np.float16), "b.wav": b.astype(np.float16)}
    audio_bank, wid = build_gpu_audio_bank(audio_dict, dev)
    eeg_bank = torch.from_numpy(eeg.transpose(0, 2, 1))
    trials = [{"gid": 0, "aid": wid["a.wav"], "bid": wid["b.wav"], "min_len": T}]

    m = DeterministicIdentityMatchModel()
    acc_true = eval_gpu_windows(m, eeg_bank, audio_bank, trials, win_sec=10, device=dev, mode="true")
    acc_shuf = eval_gpu_windows(m, eeg_bank, audio_bank, trials, win_sec=10, device=dev, mode="shuffled_eeg_time", seed=44)
    assert acc_true == 1.0, f"Expected 1.0 on correlated signal, got {acc_true}"
    assert 0.2 <= acc_shuf <= 0.8 and acc_shuf < acc_true, f"Shuffled EEG failed to destroy correlation: {acc_shuf}"


def test_s1_file_disjoint_story_asymmetry():
    mapping_path = REPO_ROOT / "data" / "audio_mapping.json"
    m = json.loads(mapping_path.read_text(encoding="utf-8"))
    s1 = m["S1"]
    te = [v for v in s1.values() if any(st in v["wavA"]["filename"].lower() or st in v["wavB"]["filename"].lower() for st in ("story5", "story6"))]
    n_a_held = sum(any(st in v["wavA"]["filename"].lower() for st in ("story5", "story6")) for v in te)
    n_b_held = sum(any(st in v["wavB"]["filename"].lower() for st in ("story5", "story6")) for v in te)
    assert len(te) == 27
    assert n_a_held == 0 and n_b_held == 27, f"Expected 0/27 vs 27/27 asymmetry, got {n_a_held} vs {n_b_held}"


if __name__ == "__main__":
    test_correct_and_reversed_score_ordering()
    test_identical_candidate_scores_tie_handling()
    test_zero_eeg_behavior_and_bias_mechanism()
    test_shuffled_eeg_destroys_alignment_and_preserves_distribution()
    test_s1_file_disjoint_story_asymmetry()
    print("ALL_EXP002_EVALUATION_UNIT_TESTS_PASSED")
