# Gate 1 Causal Ridge Diagnostic Results

**Branch:** `exp/gate1-generalization-diagnostic`  
**Runner:** `scripts/experiments/run_gate1_ridge_diagnostic.py`  
**Status:** Local split validation + 37/37 adversarial CPU tests **COMPLETE**; awaiting ~3-minute Kaggle DTU execution (raw DTU `.mat`/`.wav` files reside on Kaggle `/kaggle/input/datasets/lokeshgile/...`).

---

## 1. Verified Split & Structural Results (Completed Locally)

- **Subjects:** `18` (`S1` .. `S18`)
- **Competing Trials:** `1,080` (`60` per subject; `0` `.wav` reuse or `wavA`/`wavB` overlap within any subject)
- **Contiguous Attended-Story Blocks:** `98` total across cohort (`min = 4` in `S8, S18`; `5` in `7` subjects; `6` in `8` subjects; `max = 7` in `S7`)
- **Protocol Fold Counts:**
  - **LOSO:** `18` outer folds (`5`-fold subject-disjoint inner CV over 17 training subjects)
  - **LOTO:** `1,080` outer folds (`5`-fold trial-disjoint inner CV over 59 training trials per subject)
  - **LOBO:** `98` outer folds (`(B_s - 1)`-fold block-disjoint inner CV over remaining story blocks per subject)

---

## 2. Adversarial & Leakage Test Suite Results (`37 / 37 Passed`)

Command executed locally:
```bash
pytest tests/test_gate1_adversarial_diagnostic.py tests/test_phase2_causal_loso_runner.py tests/test_phase2_realtime_remediation.py -v
```
Result: **`37 passed in 33.54s` (`0` failures)**:
- Six-channel pre-preprocessing isolation (58 non-target channels set to `NaN` -> exact `0.0` change): **PASSED**
- Physical `µV` unit conversion (`V * 1e6 -> uV`) & pre-standardization disconnect (`0.1 µV`) / `CH3` spike (`95.65 mV`) rejection: **PASSED**
- Streaming chunk equivalence (`chunk = 1, 7, 13, 64, 250, irregular`) at **both `512 Hz` and `250 Hz`**: **PASSED** (`atol=1e-6`, bit-for-bit parity with `EXP-54 Arm C` at `512 Hz`)
- Zero future-sample leakage on EEG (`512 Hz`, `250 Hz`) and causal broadband Gammatone audio (`16 kHz`): **PASSED** (`exact 0.0` diff)
- Elimination of `+250 ms` future window-boundary lookahead (`build_window_bounded_lag_matrix`): **PASSED**
- Fold-internal standardization equivalence vs. brute-force (`< 1e-9`) & zero test-set normalization leakage: **PASSED**
- Adversarial non-contiguous story-block injection rejection (`RuntimeError`): **PASSED**
- Synthetic inverted-polarity domain-shift recovery (`LOSO < 35%` vs `LOTO > 80%` & `LOBO > 80%`, `ctrl_zero_eeg = 50.0%`): **PASSED**

---

## 3. Empirical DTU Ridge Results (`LOSO` vs `LOTO` vs `LOBO`)

> **Pending Kaggle Execution (~3 minutes on Kaggle):**  
> Run `scripts/experiments/run_gate1_ridge_diagnostic.py` on Kaggle (where `/kaggle/input/datasets/lokeshgile/dtu-eeg-raw` and `eeg-audio` are mounted). Once executed, sync `summary_statistics.json` and `per_subject_comparison.csv` back here to populate:
> 1. Per-subject `S1..S18` table (`LOSO`, `LOTO`, `LOBO`, `LOTO - LOSO`, `LOBO - LOSO`, `LOTO - LOBO`).
> 2. All 5 negative controls (`ctrl_zero_eeg`, `ctrl_shuf_eeg`, `ctrl_swap_ab`, `ctrl_mismatched_trial`, `ctrl_time_shift_10s`) across all three protocols.
> 3. Exact Kaggle wall-clock runtime and peak RSS memory.
> 4. Final answers to the 7 Gate 1 Decision Questions and the Conformer Gate 2 go/no-go decision.
