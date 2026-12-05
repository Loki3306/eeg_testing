"""
Strictly EEG-Only Causal 2-State Bayesian Attention-State Filter (Group B).

Implements:
  - Leak-free out-of-fold logistic LLR calibration (zero intercept to preserve A/B symmetry).
  - Exact 2-state symmetric Markov log-odds recursion: L_t^+ = L_t^- + LLR_EEG(t).
  - Artifact hold (LLR_EEG = 0 when SignalQualityMonitor flags invalid EEG).
  - Optional null-coupling gate (LLR_EEG = 0 when q_couple < null_threshold).
  - Calibrated posterior confidence and explicit ABSTAIN policy.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
from scipy.optimize import minimize


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


@dataclass(frozen=True)
class EEGLLRCalibrator:
    """Zero-intercept logistic calibrator mapping EEG features to LLR_EEG(t)."""

    beta_delta: float = 1.0
    beta_alpha: float = 0.0
    use_alpha: bool = False
    max_abs_llr: float = 6.0

    def compute_llr(self, delta: float, alpha_lat: float = 0.0) -> float:
        raw = self.beta_delta * float(delta)
        if self.use_alpha:
            raw += self.beta_alpha * float(alpha_lat)
        return float(np.clip(raw, -self.max_abs_llr, self.max_abs_llr))


def fit_eeg_llr_calibrator(
    val_delta: np.ndarray,
    val_labels: np.ndarray,
    val_alpha_lat: Optional[np.ndarray] = None,
    use_alpha: bool = False,
    l2_reg: float = 1e-2,
    max_abs_llr: float = 6.0,
) -> EEGLLRCalibrator:
    """
    Fits zero-intercept logistic regression weights on training-fold validation windows ONLY.
    `val_labels` must be binary in {0, 1} (1 = slot 1 / A attended, 0 = slot 2 / B attended)
    or signed in {-1, +1}.
    """
    d = np.asarray(val_delta, dtype=np.float64).reshape(-1)
    y_raw = np.asarray(val_labels, dtype=np.float64).reshape(-1)
    if len(d) == 0 or len(d) != len(y_raw):
        raise ValueError("val_delta and val_labels must be non-empty and equal length.")
    y = np.where(y_raw > 0.0, 1.0, 0.0)

    if use_alpha:
        if val_alpha_lat is None or len(val_alpha_lat) != len(d):
            raise ValueError("use_alpha=True requires val_alpha_lat matching val_delta length.")
        a = np.asarray(val_alpha_lat, dtype=np.float64).reshape(-1)
        x_mat = np.stack([d, a], axis=1)
        w0 = np.array([1.0, 0.0], dtype=np.float64)
    else:
        x_mat = d[:, None]
        w0 = np.array([1.0], dtype=np.float64)

    def _obj(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(x_mat @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Stable BCE: log(1 + exp(z)) - y * z
        bce = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * l2_reg * float(np.sum(w * w))
        grad = (x_mat.T @ (p - y)) / len(d) + l2_reg * w
        return float(bce), grad

    res = minimize(_obj, w0, method="L-BFGS-B", jac=True, bounds=[(0.05, 20.0)] + ([(-10.0, 10.0)] if use_alpha else []))
    w_hat = res.x
    return EEGLLRCalibrator(
        beta_delta=float(w_hat[0]),
        beta_alpha=float(w_hat[1]) if use_alpha else 0.0,
        use_alpha=bool(use_alpha),
        max_abs_llr=float(max_abs_llr),
    )


class BayesianAttentionStateFilter:
    """
    Causal 2-state Hidden Markov Model attention filter operating strictly on EEG evidence:
      LLR_Combined(t) = LLR_EEG(t).
    """

    def __init__(
        self,
        calibrator: Optional[EEGLLRCalibrator] = None,
        p_switch: float = 0.05,
        abstain_threshold: float = 0.65,
        null_threshold: Optional[float] = None,
    ):
        if not (0.0 < p_switch < 0.5):
            raise ValueError(f"p_switch must lie in (0, 0.5), got {p_switch}")
        if not (0.5 <= abstain_threshold < 1.0):
            raise ValueError(f"abstain_threshold must lie in [0.5, 1.0), got {abstain_threshold}")
        self.calibrator = calibrator or EEGLLRCalibrator()
        self.p_switch = float(p_switch)
        self.abstain_threshold = float(abstain_threshold)
        self.null_threshold = None if null_threshold is None else float(null_threshold)
        self.log_odds: float = 0.0

    def reset(self) -> None:
        self.log_odds = 0.0

    def step(
        self,
        delta: float,
        is_artifact: bool = False,
        alpha_lat: float = 0.0,
        q_couple: Optional[float] = None,
    ) -> Dict[str, float | str | bool]:
        # 1. Markov transition prior: P_t^-(A) = (1 - p_sw) P_{t-1}(A) + p_sw (1 - P_{t-1}(A))
        p_prev = float(_sigmoid(self.log_odds))
        p_prior = (1.0 - self.p_switch) * p_prev + self.p_switch * (1.0 - p_prev)
        p_prior_c = float(np.clip(p_prior, 1e-7, 1.0 - 1e-7))
        prior_log_odds = float(np.log(p_prior_c / (1.0 - p_prior_c)))

        # 2. EEG log-likelihood ratio update (LLR_Combined = LLR_EEG)
        gated_out = bool(is_artifact) or (
            self.null_threshold is not None and q_couple is not None and float(q_couple) < self.null_threshold
        )
        llr_eeg = 0.0 if gated_out else self.calibrator.compute_llr(delta, alpha_lat=alpha_lat)

        self.log_odds = float(np.clip(prior_log_odds + llr_eeg, -20.0, 20.0))
        prob_a = float(_sigmoid(self.log_odds))
        confidence = max(prob_a, 1.0 - prob_a)

        if confidence < self.abstain_threshold:
            decision = "ABSTAIN"
            gain_a = 0.5
        elif prob_a >= 0.5:
            decision = "A"
            gain_a = prob_a
        else:
            decision = "B"
            gain_a = prob_a

        return {
            "decision": decision,
            "prob_a": prob_a,
            "confidence": confidence,
            "llr_eeg": llr_eeg,
            "log_odds": self.log_odds,
            "gain_a": gain_a,
            "gated_out": gated_out,
        }
