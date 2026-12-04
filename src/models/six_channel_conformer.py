"""
Stage B: Six-Channel Dual-Stream Cross-Modal NeuroConformer (FT7, T7, TP7, FT8, T8, TP8).

Preserves the verified DiffAttn Macaron Conformer, SincConvEEG, CausalPhysiologicalCrossAttention,
AudioEncoder (17-ch Gammatone + Broadband + Onsets), and Anti-Symmetric Siamese Scoring Head,
while replacing the 8-channel BilateralDipoleBeamformer with a dedicated 6-channel spatial frontend.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Bilateral6ChDipoleBeamformer(nn.Module):
    """
    Dedicated 6-channel spatial frontend for TARGET_CHANNELS = [FT7, T7, TP7, FT8, T8, TP8].
    Computes homologous Left-Right temporal dipoles:
      d0 = FT7 - FT8  (ch0 - ch3)
      d1 = T7  - T8   (ch1 - ch4)
      d2 = TP7 - TP8  (ch2 - ch5)
    - Input (12, T) dual-band [6 ERP + 6 Alpha] -> outputs 18 spatial channels (9 ERP + 9 Alpha).
    - Input (6, T) single-band -> outputs 9 spatial channels.
    """

    def __init__(self, in_channels: int = 12):
        super().__init__()
        if in_channels not in (6, 12):
            raise ValueError(f"Bilateral6ChDipoleBeamformer expects 6 or 12 channels, got {in_channels}")
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 6:
            d0 = x[:, 0:1] - x[:, 3:4]
            d1 = x[:, 1:2] - x[:, 4:5]
            d2 = x[:, 2:3] - x[:, 5:6]
            return torch.cat([x, d0, d1, d2], dim=1)  # (B, 9, T)
        elif x.shape[1] == 12:
            erp, alp = x[:, :6], x[:, 6:]
            d_erp = torch.cat([erp[:, 0:1] - erp[:, 3:4], erp[:, 1:2] - erp[:, 4:5], erp[:, 2:3] - erp[:, 5:6]], dim=1)
            d_alp = torch.cat([alp[:, 0:1] - alp[:, 3:4], alp[:, 1:2] - alp[:, 4:5], alp[:, 2:3] - alp[:, 5:6]], dim=1)
            return torch.cat([erp, d_erp, alp, d_alp], dim=1)  # (B, 18, T)
        raise ValueError(f"Unexpected input channel count: {x.shape[1]}")


class SincConvEEG(nn.Module):
    """Parameterized 8-band SincNet bandpass filterbank (1.0 - 6.5 Hz) applied depthwise."""

    def __init__(self, out_bands: int = 8, kernel_size: int = 65, sample_rate: float = 64.0):
        super().__init__()
        self.out_bands = out_bands
        self.kernel_size = kernel_size if kernel_size % 2 != 0 else kernel_size + 1
        self.sample_rate = sample_rate
        self.nyquist = sample_rate / 2.0

        f1_init = torch.tensor([1.00, 1.60, 2.30, 3.00, 3.70, 4.40, 5.10, 5.80])
        f2_init = torch.tensor([1.60, 2.30, 3.00, 3.70, 4.40, 5.10, 5.80, 6.50])
        band_init = f2_init - f1_init
        self.min_low_hz = 0.5
        self.min_band_hz = 0.3

        f1_n = torch.clamp((f1_init - self.min_low_hz) / (self.nyquist - self.min_low_hz - self.min_band_hz + 1e-6), 1e-4, 1.0 - 1e-4)
        self.f1_raw = nn.Parameter(torch.log(f1_n / (1.0 - f1_n)))
        b_n = torch.clamp((band_init - self.min_band_hz) / (self.nyquist - f1_init - self.min_band_hz + 1e-6), 1e-4, 1.0 - 1e-4)
        self.band_raw = nn.Parameter(torch.log(b_n / (1.0 - b_n)))

        n = torch.linspace(0, self.kernel_size - 1, self.kernel_size)
        self.register_buffer("window", 0.54 - 0.46 * torch.cos(2 * math.pi * n / (self.kernel_size - 1)))
        self.register_buffer("t_right", torch.linspace(1, (self.kernel_size - 1) / 2, steps=(self.kernel_size - 1) // 2))

    def get_bands(self):
        f1 = self.min_low_hz + (self.nyquist - self.min_low_hz - self.min_band_hz) * torch.sigmoid(self.f1_raw)
        band = self.min_band_hz + (self.nyquist - f1 - self.min_band_hz) * torch.sigmoid(self.band_raw)
        f2 = torch.clamp(f1 + band, max=self.nyquist - 0.1)
        return f1 / self.sample_rate, f2 / self.sample_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        f1, f2 = self.get_bands()
        t = self.t_right.unsqueeze(0)
        h_r = (torch.sin(2.0 * math.pi * f2.unsqueeze(1) * t) - torch.sin(2.0 * math.pi * f1.unsqueeze(1) * t)) / (math.pi * t)
        h_c = 2.0 * (f2 - f1).unsqueeze(1)
        filters = torch.cat([torch.flip(h_r, dims=[1]), h_c, h_r], dim=1) * self.window.unsqueeze(0)
        filters = filters / (2.0 * (f2 - f1).unsqueeze(1) + 1e-8)
        out = F.conv1d(x.view(B * C, 1, T), filters.unsqueeze(1), padding=self.kernel_size // 2)
        return out.view(B, C * self.out_bands, T)


class FeedForwardModule(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, ffn_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1, bias=False)
        self.glu = nn.GLU(dim=1)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model, bias=False)
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        h = self.glu(self.pw1(self.ln(x).transpose(1, 2)))
        h = self.drop(self.pw2(self.act(self.bn(self.dw(h)))))
        return res + h.transpose(1, 2)


class DifferentialMultiheadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1, lambda_init: float = 0.8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.d_sub = self.head_dim // 2
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.lambda_q1 = nn.Parameter(torch.zeros(num_heads, self.d_sub))
        self.lambda_k1 = nn.Parameter(torch.zeros(num_heads, self.d_sub))
        self.lambda_q2 = nn.Parameter(torch.zeros(num_heads, self.d_sub))
        self.lambda_k2 = nn.Parameter(torch.zeros(num_heads, self.d_sub))
        self.lambda_init = lambda_init
        self.drop = nn.Dropout(dropout)

    def forward(self, q_in, k_in, v_in, attn_mask=None):
        B, T_q, D = q_in.shape
        T_k = k_in.shape[1]
        H, ds = self.num_heads, self.d_sub
        q = self.q_proj(q_in).view(B, T_q, H, 2, ds).permute(3, 0, 2, 1, 4)
        k = self.k_proj(k_in).view(B, T_k, H, 2, ds).permute(3, 0, 2, 1, 4)
        v = self.v_proj(v_in).view(B, T_k, H, self.head_dim).transpose(1, 2)
        s = 1.0 / math.sqrt(ds)
        a1 = torch.matmul(q[0], k[0].transpose(-2, -1)) * s
        a2 = torch.matmul(q[1], k[1].transpose(-2, -1)) * s
        if attn_mask is not None:
            m = attn_mask.unsqueeze(0).unsqueeze(0) if attn_mask.dim() == 2 else attn_mask
            a1 = a1 + m
            a2 = a2 + m
        lam = (torch.exp((self.lambda_q1 * self.lambda_k1).sum(-1)) - torch.exp((self.lambda_q2 * self.lambda_k2).sum(-1)) + self.lambda_init).clamp(0.0, 1.0).view(1, H, 1, 1)
        out = torch.matmul(self.drop(F.softmax(a1, dim=-1) - lam * F.softmax(a2, dim=-1)), v)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, T_q, D))


class ConformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 4, ffn_dim: int = 128, dropout: float = 0.1, use_diff_attn: bool = False):
        super().__init__()
        self.ffn1 = FeedForwardModule(d_model, ffn_dim, dropout)
        self.ln_sa = nn.LayerNorm(d_model)
        self.use_diff_attn = use_diff_attn
        self.sa = DifferentialMultiheadAttention(d_model, num_heads, dropout) if use_diff_attn else nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.conv = ConformerConvModule(d_model, kernel_size=31, dropout=dropout)
        self.ffn2 = FeedForwardModule(d_model, ffn_dim, dropout)
        self.final_ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        sa_in = self.ln_sa(x)
        sa_out = self.sa(sa_in, sa_in, sa_in) if self.use_diff_attn else self.sa(sa_in, sa_in, sa_in)[0]
        x = self.conv(x + self.drop(sa_out))
        return self.final_ln(x + 0.5 * self.ffn2(x))


class CausalPhysiologicalCrossAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 4, ffn_dim: int = 128, min_lag: int = -1, max_lag: int = 9, dropout: float = 0.1):
        super().__init__()
        self.min_lag, self.max_lag = min_lag, max_lag
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.cross = DifferentialMultiheadAttention(d_model, num_heads, dropout)
        self.drop = nn.Dropout(dropout)
        self.ffn = FeedForwardModule(d_model, ffn_dim, dropout)
        self.final_ln = nn.LayerNorm(d_model)
        self._mask_cache = {}

    def _mask(self, T: int, device: torch.device) -> torch.Tensor:
        key = (T, str(device))
        if key not in self._mask_cache:
            tq = torch.arange(T, device=device).unsqueeze(1)
            tk = torch.arange(T, device=device).unsqueeze(0)
            lag = tq - tk
            m = torch.full((T, T), float("-inf"), device=device)
            m[(lag >= self.min_lag) & (lag <= self.max_lag)] = 0.0
            m[0, 0] = 0.0
            self._mask_cache[key] = m
        return self._mask_cache[key]

    def forward(self, z_eeg: torch.Tensor, z_audio: torch.Tensor) -> torch.Tensor:
        m = self._mask(z_eeg.shape[1], z_eeg.device)
        kv = self.ln_kv(z_audio)
        x = z_eeg + self.drop(self.cross(self.ln_q(z_eeg), kv, kv, attn_mask=m))
        return self.final_ln(x + self.ffn(x))


class SixChannelNeuroConformer(nn.Module):
    """
    6-Channel Hardware-Matched NeuroConformer (Stage B).
    EEG Input: (B, 12, T) [6 ERP + 6 Alpha] -> Bilateral6ChDipoleBeamformer -> (B, 18, T) -> SincConvEEG -> (B, 144, T)
    Audio Input: (B, 17, T) [1 Broadband + 8 Gammatone + 8 Onsets]
    Output: anti-symmetric margin delta = S_A - S_B.
    """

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
        subsample_stride: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.beamformer = Bilateral6ChDipoleBeamformer(in_channels=eeg_channels)
        spatial_ch = 18 if eeg_channels == 12 else 9
        self.sinc_net = SincConvEEG(out_bands=8, kernel_size=65, sample_rate=64.0)
        self.eeg_proj = nn.Sequential(
            nn.Conv1d(spatial_ch * 8, d_model, kernel_size=3, stride=subsample_stride, padding=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
        )
        self.eeg_conf = nn.Sequential(*[ConformerBlock(d_model, num_heads, ffn_dim, dropout, use_diff_attn=True) for _ in range(conformer_blocks)])

        self.audio_se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(audio_bands, max(4, audio_bands // 2)), nn.SiLU(),
            nn.Linear(max(4, audio_bands // 2), audio_bands), nn.Sigmoid(),
        )
        self.audio_proj = nn.Sequential(
            nn.Conv1d(audio_bands, d_model, kernel_size=15, stride=subsample_stride, padding=7, bias=False),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
        )
        self.audio_conf = nn.Sequential(*[ConformerBlock(d_model, num_heads, ffn_dim, dropout, use_diff_attn=False) for _ in range(conformer_blocks)])

        eff_min = int(math.floor(min_lag / subsample_stride))
        eff_max = int(math.ceil(max_lag / subsample_stride))
        self.cross_attn = CausalPhysiologicalCrossAttention(d_model, num_heads, ffn_dim, eff_min, eff_max, dropout)
        self.score_head = nn.Linear(d_model, 1)

    def encode_eeg(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-6)
        feat = self.eeg_proj(self.sinc_net(self.beamformer(x_norm)))
        return self.eeg_conf(feat.transpose(1, 2))  # (B, T', D)

    def encode_audio(self, a: torch.Tensor) -> torch.Tensor:
        w = self.audio_se(a).unsqueeze(-1)
        feat = self.audio_proj(a * w)
        return self.audio_conf(feat.transpose(1, 2))  # (B, T', D)

    def score_pair(self, z_eeg: torch.Tensor, z_aud: torch.Tensor) -> torch.Tensor:
        z_cross = self.cross_attn(z_eeg, z_aud)
        pooled = (z_cross * F.normalize(z_aud, dim=-1)).mean(dim=1)
        return self.score_head(pooled).squeeze(-1)

    def forward(self, eeg: torch.Tensor, audio_a: torch.Tensor, audio_b: torch.Tensor):
        ze = self.encode_eeg(eeg)
        za = self.encode_audio(audio_a)
        zb = self.encode_audio(audio_b)
        sa = self.score_pair(ze, za)
        sb = self.score_pair(ze, zb)
        return sa - sb, (sa, sb)
