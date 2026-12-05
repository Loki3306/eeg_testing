# Gate 1 Failure Modes, Shortcut Risks & Interpretation Framework

**Purpose:** Pre-commit exact diagnostic interpretation rules *before* observing the 18-subject DTU Ridge `LOSO / LOTO / LOBO` numbers so conclusions cannot be rationalized post-hoc.

---

## 1. Pre-Committed Diagnostic Decision Matrix

Once `run_gate1_ridge_diagnostic.py` outputs `summary_statistics.json` and `per_subject_comparison.csv`, each hypothesis is tested against pre-specified signatures:

| Empirical Signature on DTU (6-Ch Causal Ridge) | Scientific Meaning | Pre-Committed Next Action |
|---|---|---|
| **Case 1: Genuine Recoverable Subject Domain Shift**<br>`LOBO > LOSO` significantly (`Wilcoxon p < 0.05`, mean gain `>= +2.0 pp`), `LOTO ≈ LOBO` (`|LOTO - LOBO| < 1.5 pp`), and `LOBO ctrl_time_shift_10s` in `48–52%` | Within-subject spatial/lag weights decode unseen story blocks cleanly without block-drift shortcuts, proving universal LOSO loses subject-specific dipole/impedance geometry. | **Justifies Subject-Specific Adaptation (Phase B)** and authorizes **Gate 2 Conformer (`B_s`-fold LOBO vs 18-fold LOSO)**. |
| **Case 2: LOTO Inflated by Story-Block / Drift Shortcut**<br>`LOTO >> LOBO` (`>= +2.0 pp`) **OR** `LOTO ctrl_time_shift_10s > 53%` while `LOBO ≈ LOSO` | Apparent within-subject LOTO gain came from adjacent-trial state/talker continuity across contiguous story runs, NOT better neural envelope tracking. | **Reject naive LOTO**; mandate `LOBO` (`98` story-block folds) for all future within-subject & calibration benchmarks. |
| **Case 3: Montage SNR Floor on Specific Subjects (`e.g., S11, S6`)**<br>Specific subjects score `~50–52%` in **all three** (`LOSO`, `LOTO`, `LOBO`), while high-SNR subjects (`S15, S2`) score `> 58–62%` | Those recordings lack linear 1–8 Hz speech-tracking SNR in the 6 around-ear channels (not a universal-model failure; **never** claim "poor focus" without external behavioral evidence). | Check whether nonlinear Conformer `LOBO` lifts those subjects; if Conformer `LOBO` is also `~50%`, no post-hoc adapter can recover unrecorded signal on those subjects. |
| **Case 4: Control Failure (`zero_eeg`, `shuf_eeg`, `mm`, or `shift10s` outside `47–53%` in LOSO/LOBO)** | Residual pipeline bug or stimulus bias. | **Halt all Conformer GPU runs immediately** and trace root cause at trial level (`per_trial_*.csv`). |

---

## 2. Structural Limitations Identified in Gate 1 Audit

1. **Variable Block Count (`B_s in {4, 5, 6, 7}`):** Fixed 6-fold story-block `GroupKFold` is invalid on 9 of 18 DTU subjects (`S2, S3, S5, S6, S8, S9, S13, S14, S18`). Any subsequent Conformer within-subject evaluation must use exact `B_s`-fold `LOBO` (`98` folds total across the 18 subjects) rather than fixed `n_splits=6`.
2. **Talker Imbalance on 4-Block Subjects (`S8`, `S18`):** `S8` (`20` male / `40` female across 4 blocks) and `S18` (`22` male / `38` female across 4 blocks) have only 2 blocks per talker gender. Holding out 1 test block + 1 inner-validation block of the same gender leaves `0` blocks of that talker gender in a single inner fold. In Ridge `LOBO`, averaging across all `B_s - 1` inner blocks and refitting on all `B_s - 1` blocks preserves both talkers in the final model; for Conformer `LOBO` (which does not refit after early stopping), inner validation on 4-block subjects should hold out the final `20%` of trials per training block (with a `1`-trial `50s` buffer) rather than dropping an entire second story block.
3. **DTU vs. ADS1299 Reference Topology Gap:** DTU `car_mode="none"` retains BioSemi's posterior/mastoid acquisition reference, whereas the pilot ADS1299 hardware placed `SRB1` (`REF`) between the eyes (nasion). Before hardware deployment, reference-invariant zero-sum spatial projections (`L-R` + `AP` bipolar differences, rank 5) must be benchmarked against `raw_plus_bilateral_9ch`.
