"""
Stage A6: Direct Six-Channel vs. Eight-Channel Montage Comparison on Identical DTU Splits.
Evaluates:
  1. target_6ch: [FT7, T7, TP7, FT8, T8, TP8]
  2. near_ear_expanded_8ch: [T7, T8, TP7, TP8, CP5, CP6, FC5, FC6]
  3. near_ear_strict_8ch: [FT7, FT8, T7, T8, TP7, TP8, P7, P8]
"""

import argparse
import json
import sys
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import DTU_EEG_ROOT, DTU_AUDIO_ROOT, OUTPUT_ROOT, AUDIO_MAPPING_PATH, TARGET_FS_HZ
from configs.montage_config import TARGET_CHANNELS, REFERENCE_8CH_EXPANDED, REFERENCE_8CH_STRICT
from configs.experiment_config import StageAConfig
from scripts.run_smoke_test import prepare_montage_dataset
from src.evaluation.ridge_baseline import evaluate_loso_ridge
from src.evaluation.metrics import subject_summary_stats, paired_montage_comparison


def main():
    parser = argparse.ArgumentParser(description="Stage A6: 6-Ch vs 8-Ch Montage Comparison (LOSO Ridge)")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--max-subjects", type=int, default=None)
    args = parser.parse_args()

    cfg = StageAConfig()
    out_dir = args.output_root / "montage_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    montages_to_run = [
        ("target_6ch", TARGET_CHANNELS),
        ("near_ear_expanded_8ch", REFERENCE_8CH_EXPANDED),
        ("near_ear_strict_8ch", REFERENCE_8CH_STRICT),
    ]

    all_subj = {}
    for name, chs in montages_to_run:
        print(f"\n=== Evaluating Montage: {name} {chs} ===")
        st, _ = prepare_montage_dataset(
            args.eeg_root, args.audio_root, args.mapping_path,
            chs, cfg, args.output_root, max_subjects=args.max_subjects,
        )
        res = evaluate_loso_ridge(st, cfg.ridge_alphas, cfg.eval_windows_sec, fs_hz=TARGET_FS_HZ, max_lag_samples=16)
        all_subj[name] = res["per_subject"]

    # Build paired comparison table
    subjects = sorted(all_subj["target_6ch"].keys(), key=lambda s: int(s[1:]))
    comp_rows = []
    for s in subjects:
        row = {"subject": s}
        for name, _ in montages_to_run:
            for w in cfg.eval_windows_sec:
                k = f"acc_{w:.0f}s"
                row[f"{name}_{k}"] = all_subj[name][s][k]
        comp_rows.append(row)
    pd.DataFrame(comp_rows).to_csv(out_dir / "montage_comparison_per_subject.csv", index=False)

    summary = {}
    for w in cfg.eval_windows_sec:
        k = f"acc_{w:.0f}s"
        a6 = [all_subj["target_6ch"][s][k] for s in subjects]
        a8e = [all_subj["near_ear_expanded_8ch"][s][k] for s in subjects]
        a8s = [all_subj["near_ear_strict_8ch"][s][k] for s in subjects]
        summary[k] = {
            "target_6ch": subject_summary_stats(a6),
            "near_ear_expanded_8ch": subject_summary_stats(a8e),
            "near_ear_strict_8ch": subject_summary_stats(a8s),
            "paired_6ch_vs_expanded8": paired_montage_comparison(a6, a8e),
            "paired_6ch_vs_strict8": paired_montage_comparison(a6, a8s),
        }

    (out_dir / "montage_comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== 6-CH vs 8-CH COMPARISON SUMMARY (5s Window) ===")
    s5 = summary["acc_5s"]
    print(f"  6-Ch Target:        {s5['target_6ch']['mean_acc']*100:.2f}%")
    print(f"  8-Ch Expanded Ref:  {s5['near_ear_expanded_8ch']['mean_acc']*100:.2f}% (Delta = {s5['paired_6ch_vs_expanded8']['mean_delta_6_minus_8']*100:+.2f} pp, p={s5['paired_6ch_vs_expanded8']['paired_p']:.4g})")
    print(f"  8-Ch Strict Ref:    {s5['near_ear_strict_8ch']['mean_acc']*100:.2f}% (Delta = {s5['paired_6ch_vs_strict8']['mean_delta_6_minus_8']*100:+.2f} pp, p={s5['paired_6ch_vs_strict8']['paired_p']:.4g})")


if __name__ == "__main__":
    main()
