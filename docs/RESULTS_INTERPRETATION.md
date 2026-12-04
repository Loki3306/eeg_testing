# Interpreting Stage A & Stage B Outputs

## Outputs Saved to `/kaggle/working/eeg_testing_outputs/`
1. **`audit/01_dataset_inventory.json` & `.csv`:** Confirms all 18 subjects (`S1`–`S18`), 512 Hz sample rates, 60 competing-talker trial intervals, and verified channel indices for `['FT7', 'T7', 'TP7', 'FT8', 'T8', 'TP8']`.
2. **`stage_a_smoke_test/ridge_6ch_summary.json` & `ridge_6ch_subject_results.csv`:**
   - Look at `acc_5s`, `acc_10s`, `acc_20s`, and `acc_full_trial` mean $\pm$ SD across 18 subjects and `p_vs_chance`.
   - **Decision Rule for Stage B:** If 6-channel LOSO Ridge exceeds chance significantly ($p < 0.01$, comparable to 8-channel `near_ear` Ridge) on 5–20 s windows, proceed to Stage B (`SixChannelNeuroConformer`). If accuracy collapses near 50% due to losing `P7/P8` or `CP5/CP6/FC5/FC6`, inspect `signal_quality_6ch.csv` and `montage_comparison_summary.json` before spending GPU hours.
3. **`montage_comparison/montage_comparison_summary.json`:** Paired $t$-test and Wilcoxon test quantifying the exact pp delta between `target_6ch`, `near_ear_expanded_8ch`, and `near_ear_strict_8ch`.
