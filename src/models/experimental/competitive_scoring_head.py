"""
Strictly Causal Competitive & Null-Calibrated Cross-Modal Scoring Head (Group A1).

Guarantees:
  1. Six-physical-channel external contract helper (`enforce_6ch_eeg_tensor`).
  2. Shift-invariant causal prefix normalization (0 future-frame dependence, 0 NaN on zero-energy inputs).
  3. Normalized least-squares projection coefficient c_{u,v} for co-modulation residualization.
  4. Left-padded causal salience network (0 future lookahead) + causal lags tau >= 0.
  5. Exact antisymmetry s_comp(B, A) == -s_comp(A, B) in eval mode.
  6. Explicit 3-term objective: L_comp + lambda_null * L_null + lambda_ign * L_ign.
"""

from __future__ import annotations
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def enforce_6ch_eeg_tensor(eeg: torch.Tensor) -> None:
    """Enforces that external EEG input is a finite 3D tensor of shape (B, 6, T)."""
    if not isinstance(eeg, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor for EEG input, got {type(eeg)}")
    if eeg.ndim != 3 or eeg.shape[1] != 6:
        raise ValueError(
            f"Six-channel contract violation: expected EEG shape (B, 6, T), got {tuple(eeg.shape)}"
        )
    if not torch.isfinite(eeg).all():
        raise ValueError("EEG input tensor contains NaN or Inf values.")


def causal_prefix_normalize(u: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Shift-invariant causal prefix zero-mean/unit-std normalization along time (dim=-1).
    At every frame t, output[:, :, t] depends ONLY on u[:, :, 0:t+1].
    Constant or zero-energy signals produce exact 0.0 with zero NaN/Inf.
    """
    if u.ndim != 3:
        raise ValueError(f"Expected 3D tensor (B, D, T), got {tuple(u.shape)}")
    u32 = u.float()
    t_len = u32.size(-1)
    if t_len == 0:
        return u32
    u0 = u32[:, :, 0:1]
    d = u32 - u0
    steps = torch.arange(1, t_len + 1, device=u32.device, dtype=torch.float32).view(1, 1, -1)
    mu_d = torch.cumsum(d, dim=-1) / steps
    var = torch.clamp(torch.cumsum(d * d, dim=-1) / steps - mu_d * mu_d, min=0.0)
    mu_u = u0 + mu_d
    return (u32 - mu_u) / torch.sqrt(var + eps)


class CompetitiveNullCalibratedHead(nn.Module):
    """
    Competitive and Null-Calibrated Cross-Modal Scoring Head (Group A1).

    Distinguishes:
      - EEG evidence supporting speaker A (s_a > s_b and s_a > s_null)
      - EEG evidence supporting speaker B (s_b > s_a and s_b > s_null)
      - Uncoupled / unsupported EEG (max(s_a, s_b) <= s_null => q_couple <= 0)
    """

    def __init__(
        self,
        d_model: int = 64,
        min_lag: int = 0,
        max_lag: int = 9,
        dropout: float = 0.35,
        eps_std: float = 1e-6,
        eps_proj: float = 1e-6,
        eta_init: float = -2.1972246,  # sigmoid(-2.1972246) ~= 0.10
    ):
        super().__init__()
        if min_lag < 0:
            raise ValueError(f"Causal scoring requires min_lag >= 0, got {min_lag}")
        if max_lag < min_lag:
            raise ValueError(f"max_lag ({max_lag}) must be >= min_lag ({min_lag})")
        self.d_model = int(d_model)
        self.min_lag = int(min_lag)
        self.max_lag = int(max_lag)
        self.num_lags = self.max_lag - self.min_lag + 1
        self.eps_std = float(eps_std)
        self.eps_proj = float(eps_proj)

        # Strictly causal salience network: left-pad (2, 0) before k=3 Conv1d
        self.sal_conv1 = nn.Conv1d(self.d_model, 32, kernel_size=3, padding=0)
        self.sal_act = nn.SiLU()
        self.sal_conv2 = nn.Conv1d(32, 1, kernel_size=1, padding=0)

        feat_dim = self.d_model * self.num_lags * 2
        self.w_couple = nn.Linear(feat_dim, 1, bias=False)
        self.w_comp = nn.Linear(feat_dim, 1, bias=False)
        self.eta_logit = nn.Parameter(torch.tensor(float(eta_init), dtype=torch.float32))
        self.dropout = nn.Dropout(dropout)

    def _causal_salience_logits(self, z_audio_hat: torch.Tensor) -> torch.Tensor:
        h = F.pad(z_audio_hat, (2, 0))
        return self.sal_conv2(self.sal_act(self.sal_conv1(h)))  # (B, 1, T)

    def residualize_pair(
        self, zu_hat: torch.Tensor, zv_hat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes normalized projection coefficient c_{u,v} = <zu_hat, zv_hat> / (||zv_hat||_2^2 + eps_proj)
        and residualized representation z_{u perp v} = zu_hat - sigmoid(eta) * c_{u,v} * zv_hat.
        """
        num = (zu_hat * zv_hat).sum(dim=-1, keepdim=True)
        den = (zv_hat * zv_hat).sum(dim=-1, keepdim=True) + self.eps_proj
        c_uv = num / den
        gamma = torch.sigmoid(self.eta_logit)
        z_perp = zu_hat - gamma * c_uv * zv_hat
        return z_perp, c_uv.squeeze(-1)

    def _lag_features(
        self, zc_hat: torch.Tensor, v_target: torch.Tensor, sal_logits: torch.Tensor
    ) -> torch.Tensor:
        bsz, d_dim, t_len = zc_hat.shape
        weights = F.softmax(sal_logits, dim=-1)  # (B, 1, t_len)
        corrs_sal = []
        corrs_unw = []
        for tau in range(self.min_lag, self.max_lag + 1):
            if t_len <= tau:
                zeros = torch.zeros((bsz, d_dim), device=zc_hat.device, dtype=zc_hat.dtype)
                corrs_sal.append(zeros)
                corrs_unw.append(zeros)
                continue
            if tau > 0:
                zc_s = zc_hat[:, :, tau:]
                v_s = v_target[:, :, :-tau]
                w_s = weights[:, :, :-tau]
            else:
                zc_s = zc_hat
                v_s = v_target
                w_s = weights
            w_norm = w_s / (w_s.sum(dim=-1, keepdim=True) + 1e-8)
            corrs_sal.append((zc_s * v_s * w_norm).sum(dim=-1))
            corrs_unw.append((zc_s * v_s).mean(dim=-1))

        phi = torch.cat(
            [
                torch.stack(corrs_sal, dim=-1).reshape(bsz, -1),
                torch.stack(corrs_unw, dim=-1).reshape(bsz, -1),
            ],
            dim=-1,
        )
        return self.dropout(phi)

    def score_single_stream(self, z_cross: torch.Tensor, z_audio: torch.Tensor, t_end: Optional[int] = None) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            zc = z_cross.float() if t_end is None else z_cross[:, :, : t_end + 1].float()
            za = z_audio.float() if t_end is None else z_audio[:, :, : t_end + 1].float()
            zc_hat = causal_prefix_normalize(zc, eps=self.eps_std)
            za_hat = causal_prefix_normalize(za, eps=self.eps_std)
            sal = self._causal_salience_logits(za_hat)
            phi = self._lag_features(zc_hat, za_hat, sal)
            return self.w_couple(phi).squeeze(-1)

    def forward_at_step(
        self,
        z_cross_a: torch.Tensor,
        z_audio_a: torch.Tensor,
        z_cross_b: torch.Tensor,
        z_audio_b: torch.Tensor,
        step_idx: Optional[int] = None,
        z_cross_null: Optional[torch.Tensor] = None,
        z_audio_null: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Evaluates competitive evidence using ONLY tokens 0..step_idx (inclusive).
        When step_idx is None, uses the full window 0..T-1.
        """
        with torch.amp.autocast("cuda", enabled=False):
            sl = slice(None) if step_idx is None else slice(0, step_idx + 1)
            zca_hat = causal_prefix_normalize(z_cross_a[:, :, sl].float(), eps=self.eps_std)
            za_hat = causal_prefix_normalize(z_audio_a[:, :, sl].float(), eps=self.eps_std)
            zcb_hat = causal_prefix_normalize(z_cross_b[:, :, sl].float(), eps=self.eps_std)
            zb_hat = causal_prefix_normalize(z_audio_b[:, :, sl].float(), eps=self.eps_std)

            sal_a = self._causal_salience_logits(za_hat)
            sal_b = self._causal_salience_logits(zb_hat)

            phi_a_raw = self._lag_features(zca_hat, za_hat, sal_a)
            phi_b_raw = self._lag_features(zcb_hat, zb_hat, sal_b)
            s_a = self.w_couple(phi_a_raw).squeeze(-1)
            s_b = self.w_couple(phi_b_raw).squeeze(-1)

            za_perp_b, c_ab = self.residualize_pair(za_hat, zb_hat)
            zb_perp_a, c_ba = self.residualize_pair(zb_hat, za_hat)
            phi_a_perp = self._lag_features(zca_hat, za_perp_b, sal_a)
            phi_b_perp = self._lag_features(zcb_hat, zb_perp_a, sal_b)

            comp_diff = self.w_comp(phi_a_perp).squeeze(-1) - self.w_comp(phi_b_perp).squeeze(-1)
            s_comp = (s_a - s_b) + comp_diff

            out: Dict[str, torch.Tensor] = {
                "s_a": s_a,
                "s_b": s_b,
                "s_comp": s_comp,
                "c_ab": c_ab,
                "c_ba": c_ba,
            }
            if z_cross_null is not None and z_audio_null is not None:
                s_null = self.score_single_stream(z_cross_null, z_audio_null, t_end=step_idx)
                out["s_null"] = s_null
                out["q_couple"] = torch.maximum(s_a, s_b) - s_null
            return s_comp, out

    def forward(
        self,
        z_cross_a: torch.Tensor,
        z_audio_a: torch.Tensor,
        z_cross_b: torch.Tensor,
        z_audio_b: torch.Tensor,
        z_cross_null: Optional[torch.Tensor] = None,
        z_audio_null: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        return self.forward_at_step(
            z_cross_a,
            z_audio_a,
            z_cross_b,
            z_audio_b,
            step_idx=None,
            z_cross_null=z_cross_null,
            z_audio_null=z_audio_null,
        )


def compute_competitive_null_loss(
    s_comp: torch.Tensor,
    s_c1: torch.Tensor,
    s_c2: torch.Tensor,
    s_null: torch.Tensor,
    target_sign: torch.Tensor,
    margin_comp: float = 0.35,
    margin_null: float = 0.35,
    temperature: float = 0.50,
    eps_ign: float = 0.25,
    lambda_null: float = 0.30,
    lambda_ign: float = 0.10,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Exact 3-term competitive and null-calibrated objective:
      L_total = L_comp + lambda_null * L_null + lambda_ign * L_ign

    Args:
      s_comp: (B,) competitive score s_comp(C1, C2).
      s_c1, s_c2: (B,) raw candidate neural-coupling scores for slot 1 and slot 2.
      s_null: (B,) raw neural-coupling score for null (time-shifted / mismatched) audio.
      target_sign: (B,) +1.0 when C1 is attended (C2 ignored), -1.0 when C2 is attended (C1 ignored).
    """
    y = target_sign.float()
    delta_oriented = y * s_comp.float()
    s1 = s_c1.float()
    s2 = s_c2.float()
    sn = s_null.float()

    is_c1_att = y > 0.0
    s_att = torch.where(is_c1_att, s1, s2)
    s_ign = torch.where(is_c1_att, s2, s1)

    p_c = torch.sigmoid(delta_oriented / temperature)
    w_f = torch.clamp(1.0 - p_c, min=0.15, max=1.0)
    loss_comp = (w_f * temperature * F.softplus((margin_comp - delta_oriented) / temperature)).mean()

    att_vs_null = s_att - sn
    loss_null = (temperature * F.softplus((margin_null - att_vs_null) / temperature)).mean()

    ign_dev = torch.abs(s_ign - sn) - eps_ign
    loss_ign = (torch.clamp(ign_dev, min=0.0) ** 2).mean()

    total = loss_comp + lambda_null * loss_null + lambda_ign * loss_ign
    return total, {
        "loss_total": total.detach(),
        "loss_comp": loss_comp.detach(),
        "loss_null": loss_null.detach(),
        "loss_ign": loss_ign.detach(),
    }
