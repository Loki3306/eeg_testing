"""
Task 1: Paired Per-Subject Statistical Comparison (8-Ch vs 6-Ch) from Kaggle Controlled Audit CSVs.
Computes mean/median diff, 95% CI, paired t-test, Wilcoxon signed-rank, and Cohen's d_z.
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import OUTPUT_ROOT


def paired_stats(a6: np.ndarray, a8: np.ndarray) -> dict:
    diff = a6 - a8
    n = len(diff)
    mean_d = float(np.mean(diff))
    med_d = float(np.median(diff))
    sd_d = float(np.std(diff, ddof=1))
    ci95 = float(stats.t.ppf(0.975, df=n - 1) * (sd_d / np.sqrt(n)))
    t_stat, p_t = stats.ttest_rel(a6, a8)
    try:
        w_stat, p_w = stats.wilcoxon(a6, a8)
    except Exception:
        w_stat, p_w = float("nan"), float("nan")
    cohen_dz = mean_d / (sd_d + 1e-12)
    return {
        "n_subjects": n,
        "mean_6ch": round(float(np.mean(a6)) * 100, 2),
        "mean_8ch": round(float(np.mean(a8)) * 100, 2),
        "mean_diff_pp": round(mean_d * 100, 2),
        "median_diff_pp": round(med_d * 100, 2),
        "ci95_diff_pp": round(ci95 * 100, 2),
        "paired_t": round(float(t_stat), 4),
        "paired_p": round(float(p_t), 4),
        "wilcoxon_p": round(float(p_w), 4),
        "cohens_dz": round(float(cohen_dz), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-dir", type=Path, default=OUTPUT_ROOT / "controlled_audit")
    args = parser.parse_args()

    out = {}
    for label, f6, f8 in [
        ("causal_6ch_vs_8ch", "B2_6ch_causal_subject_results.csv", "A2_8ch_causal_subject_results.csv"),
        ("zerophase_6ch_vs_8ch", "B1_6ch_zerophase_subject_results.csv", "A1_8ch_zerophase_subject_results.csv"),
    ]:
        df6 = pd.read_csv(args.audit_dir / f6).sort_values("subject")
        df8 = pd.read_csv(args.audit_dir / f8).sort_values("subject")
        assert list(df6["subject"]) == list(df8["subject"])
        out[label] = {}
        for col in ["acc_2s", "acc_5s", "acc_10s", "acc_20s", "acc_full_trial"]:
            out[label][col] = paired_stats(df6[col].to_numpy(), df8[col].to_numpy())

    (args.audit_dir / "paired_statistics_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
