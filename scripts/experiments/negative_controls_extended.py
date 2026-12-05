"""
Extended Negative-Control Utilities for Group A1 / A2 / Group B.

Wraps `scripts/experiments/negative_controls.py` without modifying frozen code, adding:
  - time_shift_10s: circularly shifts both candidate audio streams by >= 10s within the same trial
                    (preserving speaker identity, timbre, and recording acoustics while breaking
                    temporal EEG-speech alignment).
"""

from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np

from scripts.experiments.negative_controls import apply_trial_negative_control, apply_window_negative_control


def circular_shift_trial_audio(
    trials: List[Dict],
    shift_samples: int = 640,  # 10.0 seconds @ 64 Hz
) -> List[Dict]:
    """
    Returns shallow-copied trial dicts with `ya` and `yb` circularly shifted by `shift_samples`
    along the time axis (dim=-1). Requires trial length >= 2 * shift_samples to avoid overlap
    with true 5s window alignment; falls back to half-trial shift if trial is shorter.
    """
    if shift_samples <= 0:
        raise ValueError(f"shift_samples must be > 0, got {shift_samples}")
    out: List[Dict] = []
    for tr in trials:
        ml = int(tr["min_len"])
        eff_shift = shift_samples if ml >= 2 * shift_samples else max(1, ml // 2)
        new_tr = dict(tr)
        if "ya" in tr and tr["ya"] is not None:
            new_tr["ya"] = np.roll(tr["ya"][:, :ml], shift=eff_shift, axis=-1)
        if "yb" in tr and tr["yb"] is not None:
            new_tr["yb"] = np.roll(tr["yb"][:, :ml], shift=eff_shift, axis=-1)
        new_tr["time_shift_samples"] = eff_shift
        out.append(new_tr)
    return out


__all__ = [
    "apply_trial_negative_control",
    "apply_window_negative_control",
    "circular_shift_trial_audio",
]
