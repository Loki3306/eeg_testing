"""
Isolated Experimental Referencing & CAR Adapter (Phase 2 Remediated).

Fixes P2-03:
  - 64ch_then_select strictly verifies all 64 DTU scalp channels are present, computes CAR
    exclusively across those 64 scalp channels (never including EXG/auxiliary columns), and
    then slices TARGET_CHANNELS = [FT7, T7, TP7, FT8, T8, TP8].
  - Rejects 63-channel inputs and rejects >=65-channel inputs unless scalp_channel_names
    explicitly identifies the 64 DTU scalp channels.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Sequence
import numpy as np

from configs.montage_config import DTU_SCALP_CHANNELS, TARGET_CHANNELS, resolve_channel_indices

VALID_CAR_MODES = ("64ch_then_select", "6ch_car", "hemisphere_car", "none")
SCALP_64_NAMES = [DTU_SCALP_CHANNELS[i] for i in range(64)]


@dataclass(frozen=True)
class CARReferenceConfig:
    mode: str = "64ch_then_select"
    target_channels: tuple[str, ...] = tuple(TARGET_CHANNELS)
    reject_nonfinite: bool = True

    def validate(self) -> None:
        if self.mode not in VALID_CAR_MODES:
            raise ValueError(f"Unsupported CAR mode '{self.mode}'. Choose from {VALID_CAR_MODES}.")
        if list(self.target_channels) != TARGET_CHANNELS:
            raise ValueError(f"Target channels must match {TARGET_CHANNELS}, got {list(self.target_channels)}")


def apply_car_mode(
    eeg: np.ndarray,
    mode: str,
    scalp_channel_names: Optional[Sequence[str]] = None,
    reject_nonfinite: bool = True,
) -> np.ndarray:
    """
    Applies explicit re-referencing to continuous or chunked EEG of shape (T, C).
    Since CAR operates instantaneously along the channel axis, chunked execution equals
    continuous execution bit-for-bit.
    """
    cfg = CARReferenceConfig(mode=mode, reject_nonfinite=reject_nonfinite)
    cfg.validate()

    if eeg.ndim != 2:
        raise ValueError(f"Expected 2D (T, C) EEG array, got shape {eeg.shape}")
    if reject_nonfinite and not np.isfinite(eeg).all():
        raise ValueError("Input EEG contains NaN or Inf values prior to referencing.")

    x = eeg.astype(np.float64, copy=True)
    n_ch = x.shape[1]

    if mode == "64ch_then_select":
        if scalp_channel_names is None:
            raise ValueError("64ch_then_select requires explicit scalp_channel_names.")
        if len(scalp_channel_names) != n_ch:
            raise ValueError(f"scalp_channel_names length ({len(scalp_channel_names)}) != eeg columns ({n_ch}).")
        if n_ch < 64:
            raise ValueError(f"64ch_then_select requires 64 scalp channels, got {n_ch}.")
        # Resolve ONLY the 64 DTU scalp channels (excludes EXG1..EXG8 / aux columns from CAR mean)
        scalp_64_idx = resolve_channel_indices(list(scalp_channel_names), SCALP_64_NAMES)
        scalp_64 = x[:, scalp_64_idx]
        scalp_64_car = scalp_64 - np.mean(scalp_64, axis=1, keepdims=True)
        target_in_64 = resolve_channel_indices(SCALP_64_NAMES, TARGET_CHANNELS)
        return scalp_64_car[:, target_in_64].astype(np.float32)

    if n_ch == 6:
        if scalp_channel_names is None:
            raise ValueError("6-channel input requires explicit scalp_channel_names verifying exact order.")
        if [str(c).strip().upper() for c in scalp_channel_names] != TARGET_CHANNELS:
            raise ValueError(f"Expected 6-ch order {TARGET_CHANNELS}, got {list(scalp_channel_names)}")
        sel = x
    else:
        if scalp_channel_names is None:
            raise ValueError("scalp_channel_names required to select 6 target channels from full montage.")
        if len(scalp_channel_names) != n_ch:
            raise ValueError(f"scalp_channel_names length ({len(scalp_channel_names)}) != eeg columns ({n_ch}).")
        ch_idx = resolve_channel_indices(list(scalp_channel_names), TARGET_CHANNELS)
        sel = x[:, ch_idx]

    if mode == "none":
        return sel.astype(np.float32)
    if mode == "6ch_car":
        return (sel - np.mean(sel, axis=1, keepdims=True)).astype(np.float32)
    if mode == "hemisphere_car":
        left = sel[:, :3] - np.mean(sel[:, :3], axis=1, keepdims=True)
        right = sel[:, 3:] - np.mean(sel[:, 3:], axis=1, keepdims=True)
        return np.concatenate([left, right], axis=1).astype(np.float32)

    raise AssertionError(f"Unhandled mode: {mode}")


def car_mode_summary() -> Dict[str, str]:
    return {
        "64ch_then_select": "Select exact 64 DTU scalp channels (excluding EXG), apply 64-ch CAR, then slice 6 ear channels.",
        "6ch_car": "Select [FT7, T7, TP7, FT8, T8, TP8] first, then subtract their 6-channel mean.",
        "hemisphere_car": "Subtract L={FT7,T7,TP7} and R={FT8,T8,TP8} means independently.",
        "none": "Preserve acquisition reference without additional software CAR.",
    }
