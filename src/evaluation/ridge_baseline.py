"""Subject-Independent LOSO Ridge Stimulus Reconstruction Baseline (Stage A5 & A6)."""

from typing import Dict, List, Tuple
import numpy as np
from scipy.stats import pearsonr
from src.features.ridge_features import build_future_lagged_eeg


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r, _ = pearsonr(a, b)
    return 0.0 if np.isnan(r) else float(r)


def fit_ridge_closed_form(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Solves (X^T X + alpha I) w = X^T y stably."""
    XtX = X.T @ X
    XtX[np.diag_indices_from(XtX)] += alpha
    Xty = X.T @ y
    return np.linalg.solve(XtX, Xty)


def evaluate_loso_ridge(
    subject_trials: Dict[str, List[Dict]],
    alphas: List[float],
    eval_windows_sec: List[float],
    fs_hz: float = 64.0,
    max_lag_samples: int = 16,
) -> Dict:
    """
    Runs strict 18-fold (or N-fold) Leave-One-Subject-Out Ridge Stimulus Reconstruction.
    Alpha hyperparameter is tuned strictly on an inner validation split inside training subjects,
    NEVER on the held-out test subject.
    Each trial dict contains: 'eeg' (T, C), 'env_att' (T,), 'env_unatt' (T,), 'trial_index'.
    """
    subjects = list(subject_trials.keys())
    per_subject_results = {}
    trial_predictions = []

    for test_subj in subjects:
        train_subjs = [s for s in subjects if s != test_subj]
        # Inner validation: hold out last training subject to pick alpha
        val_subj = train_subjs[-1]
        fit_subjs = train_subjs[:-1] if len(train_subjs) > 1 else train_subjs

        # Accumulate normal equations X^T X and X^T y cleanly to avoid huge RAM concat
        n_feat = subject_trials[test_subj][0]["eeg"].shape[1] * (max_lag_samples + 1)
        XtX = np.zeros((n_feat, n_feat), dtype=np.float64)
        Xty = np.zeros(n_feat, dtype=np.float64)
        for s in fit_subjs:
            for tr in subject_trials[s]:
                X_tr = build_future_lagged_eeg(tr["eeg"], max_lag_samples)
                y_tr = tr["env_att"].astype(np.float64)
                XtX += X_tr.T @ X_tr
                Xty += X_tr.T @ y_tr

        # Select alpha on inner validation subject (5s windows)
        best_alpha = alphas[0]
        best_val_acc = -1.0
        win_val = int(5.0 * fs_hz)
        for alpha in alphas:
            XtX_reg = XtX.copy()
            XtX_reg[np.diag_indices_from(XtX_reg)] += alpha
            w = np.linalg.solve(XtX_reg, Xty)
            correct, total = 0, 0
            for tr in subject_trials[val_subj]:
                X_v = build_future_lagged_eeg(tr["eeg"], max_lag_samples)
                yhat = X_v @ w
                n_w = len(yhat) // win_val
                for wi in range(n_w):
                    sl = slice(wi * win_val, (wi + 1) * win_val)
                    ra = _pearson(yhat[sl], tr["env_att"][sl])
                    rb = _pearson(yhat[sl], tr["env_unatt"][sl])
                    correct += int(ra > rb)
                    total += 1
            val_acc = correct / max(total, 1)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_alpha = alpha

        # Refit with best_alpha on ALL training subjects
        XtX_full = XtX.copy()
        Xty_full = Xty.copy()
        if len(train_subjs) > 1:
            for tr in subject_trials[val_subj]:
                X_tr = build_future_lagged_eeg(tr["eeg"], max_lag_samples)
                y_tr = tr["env_att"].astype(np.float64)
                XtX_full += X_tr.T @ X_tr
                Xty_full += X_tr.T @ y_tr
        XtX_full[np.diag_indices_from(XtX_full)] += best_alpha
        w_final = np.linalg.solve(XtX_full, Xty_full)

        # Evaluate on held-out test subject across all requested window sizes
        win_results = {}
        for w_sec in eval_windows_sec:
            w_smp = int(round(w_sec * fs_hz))
            win_correct, win_total = 0, 0
            trial_correct = 0
            for tr in subject_trials[test_subj]:
                X_te = build_future_lagged_eeg(tr["eeg"], max_lag_samples)
                yhat = X_te @ w_final
                # Full-trial correlation
                ra_full = _pearson(yhat, tr["env_att"])
                rb_full = _pearson(yhat, tr["env_unatt"])
                if w_sec == eval_windows_sec[0]:
                    trial_predictions.append({
                        "subject": test_subj,
                        "trial_index": tr["trial_index"],
                        "r_attended": ra_full,
                        "r_unattended": rb_full,
                        "margin": ra_full - rb_full,
                        "correct_full_trial": int(ra_full > rb_full),
                    })
                trial_correct += int(ra_full > rb_full)

                n_w = len(yhat) // w_smp
                for wi in range(n_w):
                    sl = slice(wi * w_smp, (wi + 1) * w_smp)
                    ra = _pearson(yhat[sl], tr["env_att"][sl])
                    rb = _pearson(yhat[sl], tr["env_unatt"][sl])
                    win_correct += int(ra > rb)
                    win_total += 1

            win_results[f"acc_{w_sec:.0f}s"] = win_correct / max(win_total, 1)
            win_results["acc_full_trial"] = trial_correct / max(len(subject_trials[test_subj]), 1)

        per_subject_results[test_subj] = {
            "best_alpha": best_alpha,
            "inner_val_acc_5s": best_val_acc,
            **win_results,
        }

    return {"per_subject": per_subject_results, "trial_predictions": trial_predictions}
