# Gate 1 Six-Channel Generalization Diagnostic Protocol

**Objective:** Determine whether the ~60% 5s zero-shot ceiling of our 6-channel around-ear AAD system (`FT7, T7, TP7, FT8, T8, TP8`) stems from **(1) cross-subject domain shift**, **(2) poor within-subject decodability / montage SNR**, or **(3) story-block / talker shortcuts**.

---

## 1. Strict Six-Physical-Channel & Causality Contract

1. **Pre-Preprocessing Montage Slice:** Only `["FT7", "T7", "TP7", "FT8", "T8", "TP8"]` (`(T, 6)` in physical `µV`) are extracted from raw `512 Hz` DTU `.mat` data (`extract_strict_6ch_physical_uv`). The remaining 58 scalp channels and EXG channels are never read by referencing, filtering, quality monitoring, or normalization.
2. **Causal Signal Chain:**
   - `StrictCausalHardwarePreprocessor(raw_fs=512, target_fs=64, car_mode="none", use_dc_blocker=True)`: stateful causal 50 Hz notch (`sosfilt`) -> causal 24 Hz 8th-order Butterworth anti-aliasing (`sosfilt`) -> `8x` decimation to `64 Hz` -> causal 0.5 Hz 1st-order Butterworth DC blocker (`sosfilt`).
   - `PhysicalUVQualityMonitor`: evaluates physical `µV` (`min_variance_uv2 = 0.25 µV²`, `max_abs_uv = 500.0 µV`) **before** any standardization.
   - `derive_causal_9ch_speechband`: causal `1.0–8.0 Hz` 2nd-order Butterworth `sosfilt` (fresh state per trial) + deterministic internal bilateral differences (`FT7-FT8`, `T7-T8`, `TP7-TP8`) -> `(T, 9)`.
   - Audio target: `extract_strictly_causal_broadband_envelope` (8-band one-sided FIR Gammatone `lfilter` + `|u|^0.6` + causal 8 Hz `sosfilt` + arrived-sample decimation `floor(k * fs / 64)`, zero `resample_poly` lookahead, zero full-trial z-score).
3. **Window-Bounded Backward TRF (`L = 16` samples = `0..250 ms` @ `64 Hz`):**
   - Feature dimension: `P = 9 channels × 17 lags = 153`.
   - Inside any evaluation window `[s, s + W)` (`W = 320` for 5s, `640` for 10s, `1280` for 20s), row `k in [0, W - 17]` predicts `audio[s + k]` from `eeg_9ch[s + k : s + k + 17]` (`max_eeg_idx = s + W - 1 < s + W`). Zero samples outside `[s, s + W)` are accessed.
4. **Fold-Internal Standardization:**
   - Feature mean `mu_F (153,)` and std `sigma_F (153,)` and target mean `y_bar_F` are computed **exclusively from each fold's training trials** (`solve_standardized_ridge_from_stats`). Held-out validation and test trials never influence standardization.
   - Regularization grid: `alpha in {1, 10, 100, 1000, 10000, 100000}`.

---

## 2. Three Evaluation Partitions

| Protocol | Outer Folds | Outer Train Pool | Inner Validation (for `alpha`) | Outer Test Pool | Diagnostic Question Answered |
|---|---:|---|---|---|---|
| **A. LOSO** | `18` | `17` subjects (`~1,020` trials) | **5-fold subject-disjoint CV** across the 17 train subjects | `1` unseen subject (`60` trials) | Universal zero-shot cross-subject linear decodability |
| **B. LOTO** | `1,080` (`60 × 18`) | `59` trials of target subject `s` | **5-fold trial-disjoint CV** across the 59 train trials | `1` unseen trial of subject `s` | Within-subject single-trial linear ceiling (includes adjacent-block trials in training) |
| **C. LOBO** | `98` (`4..7 × 18`) | `B_s - 1` story blocks of subject `s` | **`(B_s - 1)`-fold block-disjoint CV** across remaining blocks | `1` entire contiguous story block (`3..23` trials) | True within-subject generalization across distinct story/attention blocks (`LOTO - LOBO` isolates block/drift shortcuts) |

---

## 3. Five Mandatory Negative Controls (Identical Splits & Weights)

1. **`ctrl_zero_eeg`:** Replaces test EEG with `0.0` (`r_A = r_B = 0` -> exact `50.0%` tie-handled baseline).
2. **`ctrl_shuf_eeg`:** Permutes the `64 Hz` EEG time samples inside each 5s test window prior to speech-band & lag construction.
3. **`ctrl_swap_ab`:** Swaps `(env_A, env_B) -> (env_B, env_A)` (must equal `100.0 - true_5s_acc` on non-overlapping 5s windows).
4. **`ctrl_mismatched_trial`:** Pairs test trial `i`'s EEG with `(env_A, env_B)` from a deterministic derangement partner `perm[i] != i`.
5. **`ctrl_time_shift_10s`:** Circularly shifts `(env_A, env_B)` by `+10.0 s` (`640` samples) within the **same** test trial (preserving exact talker voice identity and room acoustics while breaking temporal EEG–speech alignment).

---

## 4. Statistical Inference Rules

- **Statistical Unit:** Subject (`N = 18`), never correlated sliding windows (`~50,000+` windows).
- **Uncertainty & Hypothesis Tests:** 10,000-iteration subject-level bootstrap 95% confidence intervals, paired Wilcoxon signed-rank test, and paired Student's t-test on `LOTO - LOSO`, `LOBO - LOSO`, and `LOTO - LOBO`.
