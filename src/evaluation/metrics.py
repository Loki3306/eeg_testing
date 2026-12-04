"""Evaluation metrics, ROC-AUC, confusion matrix, and statistical tests for AAD LOSO studies."""

from typing import Dict, List
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, confusion_matrix


def compute_binary_aad_metrics(y_scores: np.ndarray, y_true: np.ndarray) -> Dict:
    """
    y_scores: attended_score - unattended_score (>0 predicts attended).
    Wait: for symmetric 2AFC trials (S_A - S_B), we evaluate with half swapped to evaluate ROC/CM.
    """
    preds = (y_scores > 0.0).astype(int)
    acc = float(np.mean(preds == y_true))
    auc = float(roc_auc_score(y_true, y_scores)) if len(np.unique(y_true)) == 2 else float("nan")
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist() if len(np.unique(y_true)) == 2 else []
    return {"accuracy": acc, "roc_auc": auc, "confusion_matrix": cm, "n": int(len(y_true))}


def subject_summary_stats(subject_accs: List[float], chance: float = 0.5) -> Dict:
    arr = np.asarray(subject_accs, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(max(n, 1))
    ci95 = float(stats.t.ppf(0.975, df=max(n - 1, 1)) * se) if n > 1 else 0.0
    t_stat, p_val = stats.ttest_1samp(arr, chance) if n > 1 else (float("nan"), float("nan"))
    return {
        "n_subjects": n,
        "mean_acc": mean,
        "std_acc": sd,
        "ci95_half_width": ci95,
        "t_vs_chance": float(t_stat),
        "p_vs_chance": float(p_val),
    }


def paired_montage_comparison(acc_6ch: List[float], acc_8ch: List[float]) -> Dict:
    a6 = np.asarray(acc_6ch, dtype=np.float64)
    a8 = np.asarray(acc_8ch, dtype=np.float64)
    diff = a6 - a8
    n = len(diff)
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    ci95 = float(stats.t.ppf(0.975, df=max(n - 1, 1)) * sd / np.sqrt(max(n, 1))) if n > 1 else 0.0
    dz = float(np.mean(diff) / sd) if sd > 1e-12 else 0.0
    t_stat, p_t = stats.ttest_rel(a6, a8) if n > 1 else (float("nan"), float("nan"))
    try:
        w_stat, p_w = stats.wilcoxon(a6, a8) if n > 1 else (float("nan"), float("nan"))
    except Exception:
        w_stat, p_w = float("nan"), float("nan")
    return {
        "n_subjects": n,
        "mean_6ch": float(np.mean(a6)),
        "mean_8ch": float(np.mean(a8)),
        "mean_delta_6_minus_8": float(np.mean(diff)),
        "median_delta_6_minus_8": float(np.median(diff)),
        "std_delta": sd,
        "ci95_delta": ci95,
        "cohens_dz": dz,
        "paired_t": float(t_stat),
        "paired_p": float(p_t),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_p": float(p_w),
    }
