"""
Isolated Experimental Spatial Difference Encoder for 6-Channel Wearable EEG (Phase 2 Remediated).

Fixes P3-04: Never silently guesses electrode positions. Requires explicit channel_names
either at construction or forward(), rejecting missing, duplicate, or misordered channels
unless allow_reorder=True is explicitly enabled (in which case permutation is recorded).

Montage order: TARGET_CHANNELS_6CH = ["FT7", "T7", "TP7", "FT8", "T8", "TP8"].
Modes:
  - raw_6ch (6)
  - raw_plus_bilateral_9ch (6 + 3 bilateral: FT7-FT8, T7-T8, TP7-TP8)
  - raw_plus_all_differences_13ch (9 + 4 AP: FT7-T7, T7-TP7, FT8-T8, T8-TP8)
"""

from __future__ import annotations
from typing import Dict, List, Optional, Sequence
import torch
import torch.nn as nn

TARGET_CHANNELS_6CH: List[str] = ["FT7", "T7", "TP7", "FT8", "T8", "TP8"]
BILATERAL_PAIRS = [(0, 3, "FT7-FT8"), (1, 4, "T7-T8"), (2, 5, "TP7-TP8")]
AP_PAIRS = [(0, 1, "FT7-T7"), (1, 2, "T7-TP7"), (3, 4, "FT8-T8"), (4, 5, "T8-TP8")]

VALID_SPATIAL_MODES = (
    "raw_6ch",
    "raw_plus_bilateral_9ch",
    "raw_plus_all_differences_13ch",
)


class SpatialDifference6Ch(nn.Module):
    """
    Strictly validated deterministic spatial feature extractor for 6-channel temporal EEG.
    """

    def __init__(
        self,
        mode: str = "raw_6ch",
        channel_names: Optional[Sequence[str]] = None,
        allow_reorder: bool = False,
        per_channel_zscore: bool = False,
    ):
        super().__init__()
        if mode not in VALID_SPATIAL_MODES:
            raise ValueError(f"Unsupported spatial mode '{mode}'. Expected one of {VALID_SPATIAL_MODES}.")
        self.mode = mode
        self.allow_reorder = bool(allow_reorder)
        self.per_channel_zscore = bool(per_channel_zscore)
        self.configured_channel_names: Optional[List[str]] = None
        self.reorder_indices: Optional[List[int]] = None
        if channel_names is not None:
            self.configured_channel_names, self.reorder_indices = self._validate_and_resolve(
                channel_names, allow_reorder=self.allow_reorder
            )

    @staticmethod
    def _validate_and_resolve(
        channel_names: Sequence[str],
        allow_reorder: bool = False,
    ) -> tuple[List[str], Optional[List[int]]]:
        normalized = [str(c).strip().upper() for c in channel_names]
        if len(normalized) != 6:
            raise ValueError(f"Expected exactly 6 channel names, got {len(normalized)}: {normalized}")
        if len(set(normalized)) != 6:
            raise ValueError(f"Duplicate channel names detected: {normalized}")
        missing = [c for c in TARGET_CHANNELS_6CH if c not in normalized]
        unknown = [c for c in normalized if c not in TARGET_CHANNELS_6CH]
        if missing or unknown:
            raise ValueError(f"Invalid 6-ch montage {normalized}. Missing={missing}, Unknown={unknown}")
        if normalized != TARGET_CHANNELS_6CH:
            if not allow_reorder:
                raise ValueError(
                    f"Exact channel order mismatch: expected {TARGET_CHANNELS_6CH}, got {normalized}. "
                    "Pass allow_reorder=True to explicitly permute."
                )
            perm = [normalized.index(c) for c in TARGET_CHANNELS_6CH]
            return normalized, perm
        return normalized, None

    @property
    def out_channels(self) -> int:
        if self.mode == "raw_6ch":
            return 6
        if self.mode == "raw_plus_bilateral_9ch":
            return 9
        return 13

    @property
    def feature_names(self) -> List[str]:
        names = list(TARGET_CHANNELS_6CH)
        if self.mode in ("raw_plus_bilateral_9ch", "raw_plus_all_differences_13ch"):
            names.extend([p[2] for p in BILATERAL_PAIRS])
        if self.mode == "raw_plus_all_differences_13ch":
            names.extend([p[2] for p in AP_PAIRS])
        return names

    def forward(self, x: torch.Tensor, channel_names: Optional[Sequence[str]] = None) -> torch.Tensor:
        if channel_names is not None:
            _, reorder_idx = self._validate_and_resolve(channel_names, allow_reorder=self.allow_reorder)
        elif self.configured_channel_names is not None:
            reorder_idx = self.reorder_indices
        else:
            raise ValueError(
                "Channel ordering must be explicitly validated: pass channel_names to __init__ or forward()."
            )

        unbatched = x.ndim == 2
        if x.ndim not in (2, 3):
            raise ValueError(f"Expected 2D (6, T) or 3D (B, 6, T) tensor, got shape {tuple(x.shape)}")
        x3 = x.unsqueeze(0) if unbatched else x
        if x3.shape[1] != 6:
            raise ValueError(f"Expected 6 EEG channels along dim=1, got {x3.shape[1]}")
        if not torch.isfinite(x3).all():
            raise ValueError("Input EEG contains NaN or Inf values.")

        if reorder_idx is not None:
            x3 = x3[:, reorder_idx, :]

        feats = [x3]
        if self.mode in ("raw_plus_bilateral_9ch", "raw_plus_all_differences_13ch"):
            d_bil = torch.cat([x3[:, i:i + 1] - x3[:, j:j + 1] for i, j, _ in BILATERAL_PAIRS], dim=1)
            feats.append(d_bil)
        if self.mode == "raw_plus_all_differences_13ch":
            d_ap = torch.cat([x3[:, i:i + 1] - x3[:, j:j + 1] for i, j, _ in AP_PAIRS], dim=1)
            feats.append(d_ap)

        out = torch.cat(feats, dim=1)
        if self.per_channel_zscore:
            out = (out - out.mean(dim=-1, keepdim=True)) / (out.std(dim=-1, keepdim=True) + 1e-6)
        return out.squeeze(0) if unbatched else out

    def describe(self) -> Dict:
        return {
            "mode": self.mode,
            "out_channels": self.out_channels,
            "feature_names": self.feature_names,
            "configured_channel_names": self.configured_channel_names,
            "reorder_indices": self.reorder_indices,
            "per_channel_zscore": self.per_channel_zscore,
        }
