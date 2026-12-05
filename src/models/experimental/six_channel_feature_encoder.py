"""
Isolated Modular Six-Channel Spatial-Frequency Feature Encoder (Phase 2 Remediated).

Fixes applied:
  - P2-02: Default forward(x, return_diagnostics=False) makes ZERO .cpu() / .item() / .numpy() calls.
  - P3-01: When fusion_strategy == 'band_attention', FrequencyAwareEEGEncoder uses fusion_mode='none'
    so no unused fusion_logits parameter exists (0 dead parameters, DDP-safe).
  - P3-04: Enforces channel_names validation via SpatialDifference6Ch.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.experimental.frequency_aware_eeg_encoder import FrequencyAwareEEGEncoder, PRESET_BANDS
from src.models.experimental.spatial_difference_6ch import SpatialDifference6Ch


class FrequencyBandAttentionFusion(nn.Module):
    """Lightweight cross-band attention pooling across K frequency branch tokens per time step."""

    def __init__(self, d_model: int, num_heads: int = 2, dropout: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.gate = nn.Linear(d_model, 1)

    def forward(self, branch_embs: List[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        stacked = torch.stack(branch_embs, dim=2)  # (B, D, K, T')
        B, D, K, Tp = stacked.shape
        tokens = stacked.permute(0, 3, 2, 1).reshape(B * Tp, K, D)
        h = self.ln(tokens)
        attn_out, _ = self.attn(h, h, h)
        tokens = tokens + attn_out
        weights = F.softmax(self.gate(tokens), dim=1)  # (B*T', K, 1)
        pooled = (tokens * weights).sum(dim=1).view(B, Tp, D).permute(0, 2, 1).contiguous()
        mean_weights = weights.view(B, Tp, K).mean(dim=(0, 1))  # (K,)
        return pooled, mean_weights


class SixChannelFeatureEncoder(nn.Module):
    """
    Isolated modular 6-channel causal EEG feature encoder.
    """

    def __init__(
        self,
        spatial_mode: str = "raw_6ch",
        band_preset: str = "erp_alpha",
        fusion_strategy: str = "learned_weights",
        out_dim: int = 64,
        n_sinc_filters: Optional[int] = None,
        subsample_stride: int = 2,
        sample_rate: float = 64.0,
        per_channel_zscore: bool = False,
        channel_names: Optional[Sequence[str]] = None,
        allow_reorder: bool = False,
        dropout: float = 0.2,
    ):
        super().__init__()
        if fusion_strategy not in ("concat", "learned_weights", "band_attention"):
            raise ValueError(f"Unknown fusion_strategy '{fusion_strategy}'")
        if band_preset not in PRESET_BANDS:
            raise ValueError(f"Unknown band_preset '{band_preset}'")

        self.spatial = SpatialDifference6Ch(
            mode=spatial_mode,
            channel_names=channel_names,
            allow_reorder=allow_reorder,
            per_channel_zscore=per_channel_zscore,
        )
        base_fusion = "none" if fusion_strategy == "band_attention" else fusion_strategy
        self.frequency = FrequencyAwareEEGEncoder(
            in_channels=self.spatial.out_channels,
            out_dim=out_dim,
            band_preset=band_preset,
            n_sinc_filters=n_sinc_filters,
            sample_rate=sample_rate,
            subsample_stride=subsample_stride,
            fusion_mode=base_fusion,
            dropout=dropout,
        )
        self.fusion_strategy = fusion_strategy
        self.band_attention = FrequencyBandAttentionFusion(d_model=out_dim) if fusion_strategy == "band_attention" else None
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor, channel_names: Optional[Sequence[str]] = None, return_diagnostics: bool = False):
        if x.ndim == 3:
            spatial_x = self.spatial(x, channel_names=channel_names)
        elif x.ndim == 4:
            B, K, C, T = x.shape
            spatial_x = torch.stack([self.spatial(x[:, k], channel_names=channel_names) for k in range(K)], dim=1)
        else:
            raise ValueError(f"Expected 3D (B, 6, T) or 4D (B, K, 6, T), got {tuple(x.shape)}")

        if not return_diagnostics:
            if self.band_attention is not None:
                emb_list, _ = self.frequency.forward_branches(spatial_x)
                fused, _ = self.band_attention(emb_list)
                return fused
            return self.frequency(spatial_x, return_diagnostics=False)

        freq_out, diag = self.frequency(spatial_x, return_diagnostics=True)
        if self.band_attention is not None:
            emb_list = [diag["branch_embeddings"][n] for n in self.frequency.band_names]
            fused, mean_w = self.band_attention(emb_list)
            diag["fusion_weights"] = {n: float(mean_w[i].detach().cpu()) for i, n in enumerate(self.frequency.band_names)}
        else:
            fused = freq_out

        diag["spatial_features"] = spatial_x
        diag["spatial_feature_names"] = self.spatial.feature_names
        diag["final_embedding"] = fused
        return fused, diag
