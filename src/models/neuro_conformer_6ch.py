"""
Separate Six-Channel Hardware-Compatible NeuroConformer Architecture
for TARGET_CHANNELS = ["FT7", "T7", "TP7", "FT8", "T8", "TP8"].

Reuses the exact NeuroConformerDecoder (Differential-Attention Conformer blocks,
SincConvEEG, AudioEncoder, Physiological Cross-Attention, Siamese Scoring Head,
and SpatialDirectionHead) while replacing ONLY the 8-channel spatial beamformer
and first Conv1d projection for genuine 6-channel (12ch dual-band) geometry:
  - Dual-band 12ch (B, 12, T) -> 6 ERP + 3 ERP dipoles + 6 Alpha + 3 Alpha dipoles = 18 spatial ch -> 144 SincNet features.
  - Zero-padding and channel duplication are never used.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple
import torch
import torch.nn as nn

from src.models.neuro_conformer import NeuroConformerDecoder


class BilateralDipoleBeamformer6Ch(nn.Module):
    """
    Extracts 3 hemispheric differential dipole pairs for [FT7, T7, TP7, FT8, T8, TP8]:
      - Anterior Temporal:  FT7 - FT8  (ch 0 - ch 3)
      - Mid-Temporal:       T7  - T8   (ch 1 - ch 4)
      - Posterior Temporal: TP7 - TP8  (ch 2 - ch 5)
    """

    def __init__(self, in_channels: int = 12):
        super().__init__()
        if in_channels not in (6, 12):
            raise ValueError(f"BilateralDipoleBeamformer6Ch expects 6 or 12 channels, got {in_channels}")
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 6:
            d0 = x[:, 0:1, :] - x[:, 3:4, :]
            d1 = x[:, 1:2, :] - x[:, 4:5, :]
            d2 = x[:, 2:3, :] - x[:, 5:6, :]
            return torch.cat([x, d0, d1, d2], dim=1)  # (B, 9, T)
        d_erp0 = x[:, 0:1, :] - x[:, 3:4, :]
        d_erp1 = x[:, 1:2, :] - x[:, 4:5, :]
        d_erp2 = x[:, 2:3, :] - x[:, 5:6, :]
        d_alp0 = x[:, 6:7, :] - x[:, 9:10, :]
        d_alp1 = x[:, 7:8, :] - x[:, 10:11, :]
        d_alp2 = x[:, 8:9, :] - x[:, 11:12, :]
        return torch.cat(
            [x[:, :6, :], d_erp0, d_erp1, d_erp2, x[:, 6:, :], d_alp0, d_alp1, d_alp2],
            dim=1,
        )  # (B, 18, T)


class SixChannelNeuroConformerDecoder(nn.Module):
    """Separate 6-channel hardware-compatible NeuroConformer-v4 decoder."""

    def __init__(
        self,
        eeg_channels: int = 12,
        audio_bands: int = 17,
        d_model: int = 64,
        conformer_blocks: int = 2,
        num_heads: int = 4,
        ffn_dim: int = 128,
        min_lag: int = -2,
        max_lag: int = 18,
        dropout: float = 0.25,
        head_dropout: float = 0.35,
        subsample_stride: int = 2,
    ):
        super().__init__()
        base = NeuroConformerDecoder(
            eeg_channels=16,
            audio_bands=audio_bands,
            d_model=d_model,
            conformer_blocks=conformer_blocks,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            min_lag=min_lag,
            max_lag=max_lag,
            dropout=dropout,
            head_dropout=head_dropout,
            subsample_stride=subsample_stride,
        )
        spatial_ch = 18 if eeg_channels == 12 else 9
        sinc_out_ch = spatial_ch * 8  # 144 for dual-band, 72 for single-band
        base.eeg_encoder.beamformer = BilateralDipoleBeamformer6Ch(in_channels=eeg_channels)
        base.eeg_encoder.proj[0] = nn.Conv1d(
            sinc_out_ch, d_model, kernel_size=3, stride=subsample_stride, padding=1, bias=False
        )
        self.model = base

    def forward(self, eeg: torch.Tensor, audio_a: torch.Tensor, audio_b: torch.Tensor, return_spatial: bool = False):
        return self.model(eeg, audio_a, audio_b, return_spatial=return_spatial)


def load_compatible_weights_from_8ch(model_6ch: SixChannelNeuroConformerDecoder, ckpt_8ch_path: Path) -> Tuple[int, int]:
    """
    Transfers 178 / 179 compatible tensors from hybrid_neuro_conformer_seed44.pt
    (audio_encoder, sinc_net, Differential-Attention Conformer blocks, classifier_head, spatial_head)
    while leaving ONLY eeg_encoder.proj.0.weight (144ch vs 192ch) freshly initialized.
    """
    raw_st = torch.load(ckpt_8ch_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in raw_st:
        raw_st = raw_st["model_state_dict"]
    clean_st: Dict[str, torch.Tensor] = {
        (f"model.{k}" if not k.startswith("model.") else k): v for k, v in raw_st.items()
    }
    target_st = model_6ch.state_dict()
    compatible = {k: v for k, v in clean_st.items() if k in target_st and v.shape == target_st[k].shape}
    model_6ch.load_state_dict(compatible, strict=False)
    return len(compatible), len(target_st) - len(compatible)
