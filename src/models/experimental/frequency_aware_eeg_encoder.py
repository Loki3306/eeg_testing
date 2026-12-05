"""
Isolated Experimental Real-Time Causal Frequency-Aware EEG Encoder (Phase 2 Remediated).

Fixes applied from Phase 2 Deep Audit:
  - P1-02 (Causal Filtering): Eliminates centered padding (padding=kernel_size//2). Uses strictly
    causal left-only FIR convolution F.pad(x, (K-1, 0)) + streaming state buffer (B, C, K-1)
    via filter_chunk(x_chunk, state) -> (y_chunk, new_state). Group delay tau_g = (K-1)/(2*fs) = 500 ms.
  - P2-04 (Beta Coverage): Uses 8 sub-filters by default for Beta (13-26 Hz) vs 4 for narrower bands,
    eliminating the -5.95 dB interior passband dips.
  - P3-02 (Strict Bounds): Rejects negative/zero cutoffs, invalid fs, out_filters < 1, non-finite inputs.
  - P3-01 / P2-02: Supports fusion_mode='none' (no dead fusion_logits) and omits .cpu() host syncs
    when return_diagnostics=False. Caches eval() Sinc kernels to avoid recomputation.
"""

from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

PRESET_BANDS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "erp_alpha": {
        "erp": (1.0, 6.5),
        "alpha": (8.0, 13.0),
    },
    "four_band": {
        "delta": (1.0, 4.0),
        "theta": (4.0, 8.0),
        "alpha": (8.0, 13.0),
        "beta": (13.0, 26.0),
    },
}

DEFAULT_FILTERS_PER_BAND: Dict[str, int] = {
    "erp": 4,
    "delta": 4,
    "theta": 4,
    "alpha": 4,
    "beta": 8,  # 8 sub-filters prevent -5.95 dB ripple across 13-26 Hz
}


class BandConstrainedSincFilter(nn.Module):
    """
    Strictly causal learnable Hamming-windowed Sinc bandpass filterbank constrained within
    [band_min_hz, band_max_hz] with unity center-frequency passband normalization.

    Causality:
      y[t] depends strictly on x[t - (K - 1) .. t]. Algorithmic group delay = (K - 1) / (2 * fs).
      Streaming state shape: (B, C, K - 1).
    """

    def __init__(
        self,
        band_min_hz: float,
        band_max_hz: float,
        out_filters: int = 4,
        kernel_size: int = 65,
        sample_rate: float = 64.0,
        min_bw_hz: float = 0.4,
    ):
        super().__init__()
        for val, label in (
            (band_min_hz, "band_min_hz"),
            (band_max_hz, "band_max_hz"),
            (sample_rate, "sample_rate"),
            (min_bw_hz, "min_bw_hz"),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"{label} must be finite, got {val}")
        if sample_rate <= 0.0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        if out_filters < 1:
            raise ValueError(f"out_filters must be >= 1, got {out_filters}")
        if min_bw_hz <= 0.0:
            raise ValueError(f"min_bw_hz must be > 0, got {min_bw_hz}")
        if band_min_hz <= 0.0:
            raise ValueError(f"band_min_hz must be > 0, got {band_min_hz}")
        if band_max_hz <= band_min_hz:
            raise ValueError(f"band_max_hz ({band_max_hz}) must be > band_min_hz ({band_min_hz})")
        if band_max_hz >= sample_rate / 2.0:
            raise ValueError(f"band_max_hz={band_max_hz} must be < Nyquist ({sample_rate / 2.0})")
        if band_max_hz - band_min_hz < min_bw_hz:
            raise ValueError(f"Band span [{band_min_hz}, {band_max_hz}] narrower than min_bw_hz={min_bw_hz}")

        self.band_min_hz = float(band_min_hz)
        self.band_max_hz = float(band_max_hz)
        self.out_filters = int(out_filters)
        self.kernel_size = kernel_size if kernel_size % 2 != 0 else kernel_size + 1
        self.sample_rate = float(sample_rate)
        self.min_bw_hz = float(min_bw_hz)
        self.group_delay_samples = (self.kernel_size - 1) / 2.0
        self.group_delay_ms = self.group_delay_samples * 1000.0 / self.sample_rate

        band_span = self.band_max_hz - self.band_min_hz
        # 60% overlapping sub-bands so adjacent -3 dB edges cross cleanly without passband dips
        bw_target = min(band_span, max(self.min_bw_hz + 0.05, (band_span / self.out_filters) * 1.6))
        if self.out_filters == 1:
            f1_init = torch.tensor([self.band_min_hz])
        else:
            f1_init = torch.linspace(self.band_min_hz, max(self.band_min_hz, self.band_max_hz - bw_target), self.out_filters)
        bw_init = torch.clamp(torch.full_like(f1_init, bw_target), max=self.band_max_hz - f1_init)
        span_total = max(band_span - self.min_bw_hz, 1e-3)

        f1_n = torch.clamp((f1_init - self.band_min_hz) / span_total, 1e-3, 1.0 - 1e-3)
        self.f1_raw = nn.Parameter(torch.log(f1_n / (1.0 - f1_n)))

        rem_span = torch.clamp(self.band_max_hz - f1_init - self.min_bw_hz, min=1e-3)
        bw_n = torch.clamp((bw_init - self.min_bw_hz) / rem_span, 1e-3, 1.0 - 1e-3)
        self.band_raw = nn.Parameter(torch.log(bw_n / (1.0 - bw_n)))

        n = torch.linspace(0, self.kernel_size - 1, self.kernel_size)
        self.register_buffer("window", 0.54 - 0.46 * torch.cos(2.0 * math.pi * n / (self.kernel_size - 1)))
        self.register_buffer("t_right", torch.linspace(1, (self.kernel_size - 1) / 2, steps=(self.kernel_size - 1) // 2))
        self._cached_kernels: Optional[torch.Tensor] = None

    def train(self, mode: bool = True):
        if mode:
            self._cached_kernels = None
        return super().train(mode)

    def get_cutoffs_hz(self) -> Tuple[torch.Tensor, torch.Tensor]:
        span = max(self.band_max_hz - self.band_min_hz - self.min_bw_hz, 1e-4)
        f1 = self.band_min_hz + span * torch.sigmoid(self.f1_raw)
        rem = torch.clamp(self.band_max_hz - f1 - self.min_bw_hz, min=0.0)
        bw = self.min_bw_hz + rem * torch.sigmoid(self.band_raw)
        f2 = torch.clamp(f1 + bw, max=self.band_max_hz)
        return f1, f2

    def build_kernels(self) -> torch.Tensor:
        if not self.training and self._cached_kernels is not None:
            if self._cached_kernels.device == self.f1_raw.device and self._cached_kernels.dtype == self.f1_raw.dtype:
                return self._cached_kernels
        with torch.amp.autocast("cuda", enabled=False):
            f1_hz, f2_hz = self.get_cutoffs_hz()
            f1 = f1_hz / self.sample_rate
            f2 = f2_hz / self.sample_rate
            t = self.t_right.unsqueeze(0)
            h_r = (torch.sin(2.0 * math.pi * f2.unsqueeze(1) * t) - torch.sin(2.0 * math.pi * f1.unsqueeze(1) * t)) / (math.pi * t)
            h_c = 2.0 * (f2 - f1).unsqueeze(1)
            kernels = torch.cat([torch.flip(h_r, dims=[1]), h_c, h_r], dim=1) * self.window.unsqueeze(0)
            fc = 0.5 * (f1 + f2)
            idx = torch.arange(-(self.kernel_size // 2), (self.kernel_size // 2) + 1, device=kernels.device, dtype=kernels.dtype)
            cos_ref = torch.cos(2.0 * math.pi * fc.unsqueeze(1) * idx.unsqueeze(0))
            center_gain = (kernels * cos_ref).sum(dim=1, keepdim=True).clamp(min=1e-4)
            out_k = kernels / center_gain
        if not self.training:
            self._cached_kernels = out_k.detach()
        return out_k

    def filter_chunk(
        self,
        x_chunk: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Stateful strictly-causal streaming FIR filter.
        Args:
            x_chunk: (B, C, T_chunk)
            state:   Optional history buffer (B, C, K - 1). Zero-initialized if None.
        Returns:
            y_chunk:   (B, C * out_filters, T_chunk)
            new_state: (B, C, K - 1) detached history buffer for next chunk.
        """
        B, C, T_c = x_chunk.shape
        hist_len = self.kernel_size - 1
        if state is None:
            buf = torch.zeros((B, C, hist_len), dtype=x_chunk.dtype, device=x_chunk.device)
        else:
            if state.shape != (B, C, hist_len):
                raise ValueError(f"Expected state shape {(B, C, hist_len)}, got {tuple(state.shape)}")
            buf = state

        combined = torch.cat([buf, x_chunk], dim=-1)  # (B, C, hist_len + T_c)
        new_state = combined[:, :, -hist_len:].detach().clone()
        kernels = self.build_kernels().to(dtype=x_chunk.dtype)  # (out_filters, K)
        out = F.conv1d(combined.reshape(B * C, 1, hist_len + T_c), kernels.unsqueeze(1), padding=0)
        return out.reshape(B, C * self.out_filters, T_c), new_state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.filter_chunk(x, state=None)
        return y


class FrequencyBranchEncoder(nn.Module):
    """Independent causal frequency filterbank + causal temporal feature extractor for one band."""

    def __init__(
        self,
        in_channels: int,
        band_min_hz: float,
        band_max_hz: float,
        out_dim: int = 64,
        n_sinc_filters: int = 4,
        kernel_size: int = 65,
        sample_rate: float = 64.0,
        subsample_stride: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.subsample_stride = int(subsample_stride)
        self.filterbank = BandConstrainedSincFilter(
            band_min_hz=band_min_hz,
            band_max_hz=band_max_hz,
            out_filters=n_sinc_filters,
            kernel_size=kernel_size,
            sample_rate=sample_rate,
        )
        # Strictly causal temporal convolutions (left-only padding, zero future look-ahead)
        self.conv1 = nn.Conv1d(in_channels * n_sinc_filters, out_dim, kernel_size=3, stride=subsample_stride, padding=0, bias=False)
        self.bn1 = nn.BatchNorm1d(out_dim)
        self.act1 = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.dw = nn.Conv1d(out_dim, out_dim, kernel_size=5, padding=0, groups=out_dim, bias=False)
        self.pw = nn.Conv1d(out_dim, out_dim, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.act2 = nn.SiLU()

    def _temporal_forward(self, filtered: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.bn1(self.conv1(F.pad(filtered, (2, 0)))))
        h = self.drop(h)
        h = self.act2(self.bn2(self.pw(self.dw(F.pad(h, (4, 0))))))
        return h

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        filtered = self.filterbank(x)
        return self._temporal_forward(filtered), filtered


class FrequencyAwareEEGEncoder(nn.Module):
    """
    Isolated real-time causal multi-branch frequency-aware EEG encoder.
    """

    def __init__(
        self,
        in_channels: int = 6,
        out_dim: int = 64,
        band_preset: str = "erp_alpha",
        custom_bands: Optional[Dict[str, Tuple[float, float]]] = None,
        n_sinc_filters: Optional[int] = None,
        n_sinc_filters_map: Optional[Dict[str, int]] = None,
        kernel_size: int = 65,
        sample_rate: float = 64.0,
        subsample_stride: int = 2,
        fusion_mode: str = "learned_weights",
        dropout: float = 0.2,
    ):
        super().__init__()
        if custom_bands is not None:
            bands = dict(custom_bands)
        elif band_preset in PRESET_BANDS:
            bands = PRESET_BANDS[band_preset]
        else:
            raise ValueError(f"Unknown band_preset '{band_preset}'. Choose from {list(PRESET_BANDS.keys())}.")

        if fusion_mode not in ("learned_weights", "concat", "none"):
            raise ValueError(f"Unsupported fusion_mode '{fusion_mode}'.")

        self.in_channels = in_channels
        self.out_dim = out_dim
        self.band_names: List[str] = list(bands.keys())
        self.band_ranges = bands
        self.fusion_mode = fusion_mode
        self.subsample_stride = subsample_stride

        fmap = n_sinc_filters_map or {}
        self.branches = nn.ModuleDict({
            name: FrequencyBranchEncoder(
                in_channels=in_channels,
                band_min_hz=lo,
                band_max_hz=hi,
                out_dim=out_dim,
                n_sinc_filters=fmap.get(name, n_sinc_filters if n_sinc_filters is not None else DEFAULT_FILTERS_PER_BAND.get(name, 4)),
                kernel_size=kernel_size,
                sample_rate=sample_rate,
                subsample_stride=subsample_stride,
                dropout=dropout,
            )
            for name, (lo, hi) in bands.items()
        })

        if fusion_mode == "learned_weights":
            self.fusion_logits = nn.Parameter(torch.zeros(len(self.band_names)))
        elif fusion_mode == "concat":
            self.concat_proj = nn.Sequential(
                nn.Conv1d(out_dim * len(self.band_names), out_dim, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_dim),
                nn.SiLU(),
            )

    def forward_branches(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], Dict[str, torch.Tensor]]:
        if x.ndim == 3:
            if x.shape[1] != self.in_channels:
                raise ValueError(f"Expected in_channels={self.in_channels}, got {x.shape[1]}")
            per_band_inputs = {name: x for name in self.band_names}
        elif x.ndim == 4:
            if x.shape[1] != len(self.band_names) or x.shape[2] != self.in_channels:
                raise ValueError(
                    f"Expected 4D input (B, {len(self.band_names)}, {self.in_channels}, T), got {tuple(x.shape)}"
                )
            per_band_inputs = {name: x[:, idx] for idx, name in enumerate(self.band_names)}
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(x.shape)}")

        emb_list: List[torch.Tensor] = []
        branch_filt: Dict[str, torch.Tensor] = {}
        for name in self.band_names:
            emb, filt = self.branches[name](per_band_inputs[name])
            emb_list.append(emb)
            branch_filt[name] = filt
        return emb_list, branch_filt

    def forward(self, x: torch.Tensor, return_diagnostics: bool = False):
        emb_list, branch_filt = self.forward_branches(x)

        if self.fusion_mode == "learned_weights":
            weights = F.softmax(self.fusion_logits, dim=0)
            stacked = torch.stack(emb_list, dim=0)
            fused = torch.sum(weights.view(-1, 1, 1, 1) * stacked, dim=0)
        elif self.fusion_mode == "concat":
            fused = self.concat_proj(torch.cat(emb_list, dim=1))
            weights = None
        else:
            fused = emb_list
            weights = None

        if not return_diagnostics:
            return fused

        # Diagnostics built ONLY when explicitly requested (never in default forward)
        if weights is not None:
            w_dict = {n: float(weights[i].detach().cpu()) for i, n in enumerate(self.band_names)}
        else:
            w_dict = {n: 1.0 / len(self.band_names) for n in self.band_names}
        cutoffs = {}
        for n in self.band_names:
            f1, f2 = self.branches[n].filterbank.get_cutoffs_hz()
            cutoffs[n] = (f1.detach().cpu(), f2.detach().cpu())

        return fused, {
            "branch_embeddings": {n: emb_list[i] for i, n in enumerate(self.band_names)},
            "branch_filtered": branch_filt,
            "fusion_weights": w_dict,
            "band_cutoffs_hz": cutoffs,
        }
