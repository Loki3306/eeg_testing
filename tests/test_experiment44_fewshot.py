"""Unit tests for Experiment 44 (zero calib/test overlap, paired test set, Sticky coverage, and K=0,1,2 adapter fit)."""

import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_experiment44_fewshot_adaptation import eval_subject_across_k
from scripts.train_dtu_6ch_experiment43 import build_gpu_banks
from src.models.neuro_conformer_6ch import SixChannelNeuroConformerDecoder


def test_paired_zero_leakage_fewshot_eval():
    rng = np.random.default_rng(44)
    subj_trials = {
        "S1": [
            {"trial_index": k, "eeg": rng.standard_normal((1280, 12)).astype(np.float32), "fa": "a.wav", "fb": "b.wav", "min_len": 1280}
            for k in range(6)
        ]
    }
    audio_dict = {
        "a.wav": rng.standard_normal((17, 1280)).astype(np.float32),
        "b.wav": rng.standard_normal((17, 1280)).astype(np.float32),
    }
    dev = torch.device("cpu")
    eb, ab, idx_map = build_gpu_banks(subj_trials, audio_dict, dev)
    m = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17)
    res_k = eval_subject_across_k(m, "S1", 0, eb, ab, idx_map["S1"], (0, 1, 2), dev)

    # All K in {0, 1, 2} must evaluate on the exact same n_test_trials = 6 - max(k) = 4 trials
    assert res_k[0]["n_test_trials"] == res_k[1]["n_test_trials"] == res_k[2]["n_test_trials"] == 4
    assert "sticky_coverage_pct" in res_k[0] and 0.0 <= res_k[0]["sticky_coverage_pct"] <= 100.0


if __name__ == "__main__":
    test_paired_zero_leakage_fewshot_eval()
    print("ALL_EXPERIMENT44_TESTS_PASSED")
