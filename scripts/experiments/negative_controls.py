"""
Deterministic Negative-Control Execution Utilities (Fixes P3-05).

Implements all 5 controls declared by EXP-54..57:
  - zero_eeg:          zeros EEG tensor
  - shuffled_eeg_time: permutes EEG time axis reproducibly
  - swap_ab:           swaps candidate streams (A, B) -> (B, A)
  - mismatched_trial:  pairs each trial's EEG with genuinely mismatched trial audio (derangement)
  - label_perm:        reproducibly permutes TRAINING labels only (test labels never touched)
"""

from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np


def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    if n < 2:
        raise ValueError("mismatched_trial requires at least 2 trials for a valid derangement.")
    perm = rng.permutation(n)
    while np.any(perm == np.arange(n)):
        perm = rng.permutation(n)
    return perm


def apply_trial_negative_control(
    trials: List[Dict],
    control_mode: str,
    seed: int = 44,
    is_training_split: bool = False,
) -> List[Dict]:
    """
    Applies deterministic trial-level negative controls ('true', 'mismatched_trial', 'label_perm').
    """
    rng = np.random.default_rng(seed)
    if control_mode == "true":
        return list(trials)

    if control_mode == "mismatched_trial":
        perm = _derangement(len(trials), rng)
        out = []
        for i, tr in enumerate(trials):
            src = trials[int(perm[i])]
            new_tr = dict(tr)
            new_tr["ya"] = src["ya"]
            new_tr["yb"] = src["yb"]
            if "aid" in src and "bid" in src:
                new_tr["aid"] = src["aid"]
                new_tr["bid"] = src["bid"]
            new_tr["min_len"] = min(int(tr["min_len"]), int(src["min_len"]))
            out.append(new_tr)
        return out

    if control_mode == "label_perm":
        if not is_training_split:
            raise ValueError("label_perm may ONLY be applied to training data; test labels must remain untouched.")
        perm = rng.permutation(len(trials))
        out = []
        for i, tr in enumerate(trials):
            new_tr = dict(tr)
            # Reproducibly permute attended/unattended assignment in training split
            if int(perm[i]) % 2 == 1:
                new_tr["ya"], new_tr["yb"] = tr["yb"], tr["ya"]
                if "aid" in tr and "bid" in tr:
                    new_tr["aid"], new_tr["bid"] = tr["bid"], tr["aid"]
            out.append(new_tr)
        return out

    raise ValueError(f"Unsupported trial negative control '{control_mode}'.")


def apply_window_negative_control(
    eeg: np.ndarray,
    ya: np.ndarray,
    yb: np.ndarray,
    control_mode: str,
    seed: int = 44,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if control_mode == "true":
        return eeg, ya, yb
    if control_mode == "zero_eeg":
        return np.zeros_like(eeg), ya, yb
    if control_mode == "shuffled_eeg_time":
        perm = rng.permutation(eeg.shape[-1])
        return eeg[..., perm], ya, yb
    if control_mode == "swap_ab":
        return eeg, yb, ya
    raise ValueError(f"Unsupported window negative control '{control_mode}'.")
