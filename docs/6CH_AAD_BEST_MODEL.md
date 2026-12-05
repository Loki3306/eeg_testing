# 6-Channel Causal AAD Frozen Baseline Manifest

> **Protection Policy:**  
> This branch represents the frozen best-current six-channel AAD baseline. New research experiments must be developed on separate experimental branches. Existing baseline code, checkpoints, preprocessing, and evaluation artifacts must not be modified in place.

## How Future Agents Should Use This Branch

1. **Read this document first** before touching any code or launching experiments.
2. **Treat `best/6ch-aad-current-best` as the reference implementation.** Never commit experimental modifications directly onto this branch.
3. **Create new experiment branches from this frozen baseline** (e.g., `git checkout -b exp/group-a-competitive-tracking best/6ch-aad-current-best`).
4. **Never silently replace the frozen model** with an experimental model or alter preprocessing/evaluation protocols in place.
5. **Never run heavy training/LOSO jobs locally**; all training runs on Kaggle (`2x Tesla T4`), while local CPU unit tests verify code integrity.

---

## A. Identity

| Field | Value |
|---|---|
| **Repository** | `eeg_testing` (`c:\Users\lokes\OneDrive\Documents\GitHub\eeg_testing`) |
| **Branch Name** | `best/6ch-aad-current-best` |
| **Frozen Code Commit** | `bc9f9ac` (`Phase 2: strictly causal 6-ch pipeline, P0-P3 fixes, and EXP-54..57 LOSO runner`) |
| **Git Tag** | `v2.0-6ch-aad-frozen-code` (points to `bc9f9ac`) |
| **Freeze Date** | `2026-12-05` |
| **Model Class** | `CausalSixChannelNeuroConformer` (`scripts/experiments/run_phase2_causal_loso.py`) |
| **Best Validated (18-Subj) Config** | `EXP-54 Arm A`: `car_mode="64ch_then_select"`, `spatial_mode="raw_plus_bilateral_9ch"`, `band_preset="erp_alpha"`, `fusion_strategy="learned_weights"` |
| **Best Provisional 6-Physical-Ch Config** | `EXP-54 Arm C`: `car_mode="none"`, `spatial_mode="raw_plus_bilateral_9ch"`, `band_preset="erp_alpha"`, `fusion_strategy="learned_weights"` |
| **Checkpoint Status** | **From-scratch per-fold LOSO (`checkpoint_path=None`, enforced by `P0-01` `validate_strict_loso_config`).** Per-fold weights are generated and stored on Kaggle under `/kaggle/working/eeg_testing_outputs/phase2/<exp_name>/fold_<sid>.pt` (not committed to Git). Legacy pre-Phase-2 checkpoint `checkpoints/hybrid_neuro_conformer_seed44.pt` is preserved in repo but **not** used by Phase 2 LOSO. |
| **Parameter Count** | **340,092** total (`feat_enc=23,186`, `eeg_conf=129,408`, `audio_enc=146,409`, `cross_attn=33,600`, `scoring=7,489`) |

---

## B. Architecture & Pipeline

| Component | Specification |
|---|---|
| **Physical Input Channels** | 6 around-ear channels: `["FT7", "T7", "TP7", "FT8", "T8", "TP8"]` (`TARGET_CHANNELS` in `configs/montage_config.py`) |
| **Derived Spatial Feature Count** | **9 channels** (`raw_plus_bilateral_9ch`: 6 raw + 3 bilateral differences `FT7-FT8`, `T7-T8`, `TP7-TP8`; matrix rank = 6) |
| **Frequency Bands** | `erp_alpha` (0.5–13 Hz cortical envelope-tracking & alpha range via `SixChannelFeatureEncoder`) |
| **Spatial Transformation** | `SpatialDifference6Ch(mode="raw_plus_bilateral_9ch", channel_names=TARGET_CHANNELS)` |
| **Fusion Strategy** | `learned_weights` (softmax scalar frequency weighting across branches) |
| **EEG Encoder Backbone** | `SixChannelFeatureEncoder` (stride 2 -> 32 Hz, `d_model=64`) + `CausalConformerBlock x 2` (`num_heads=4`, `ffn_dim=128`, `conv_kernel=31`, `DifferentialMultiheadAttention`, `dropout=0.25`) |
| **Audio Encoder Backbone** | `CausalAudioEncoder`: 17-ch causal Gammatone (`1 broadband + 8 ERB envelopes + 8 half-wave rectified onsets`, 64 Hz) -> SE channel gating -> left-padded `Conv1d(k=15, stride=2)` -> `CausalConformerBlock x 2` (`d_model=64`) |
| **Cross-Modal Attention & Scoring** | `CausalPhysiologicalCrossAttention` (`min_lag=0`, `max_lag=18` at 64 Hz -> `[0, 9]` at 32 Hz, strictly causal) -> `SiameseCrossModalScoringHead` (`head_dropout=0.35`) |
| **Preprocessing Sequence** | `CausalStreamingPreprocessor6Ch`: stateful causal 50 Hz notch + anti-aliasing SOS (`sosfilt` with `zi/zf`), decimation `512 Hz -> 64 Hz`, optional `CausalBaselineRemover` (1st-order 0.5 Hz Butterworth HPF), CAR (`64ch_then_select` or `none`), `CausalRunningNormalizer` (online Welford) |
| **Causality Guarantees** | **100% strictly causal**: zero `filtfilt`/`sosfiltfilt`, zero full-trial z-scoring, zero future attention tokens (upper-triangular `-inf` mask), left-only Conformer conv padding (`kernel_size - 1, 0`), `min_lag=0` |
| **Sampling Frequency** | Raw EEG `512 Hz` -> Preprocessed `64 Hz` -> Latent Conformer rate `32 Hz` |

---

## C. Verified Performance

> **Important Methodological Distinction:**  
> `EXP-54 Arm A` (`64ch_then_select`) is the **best fully validated 18-subject LOSO model**, but uses 64-channel scalp CAR during preprocessing.  
> `EXP-54 Arm C` (`none`) is the **best provisional 6-physical-channel candidate** (zero 64-ch cap dependence), but has only been evaluated on the 4-subject screen (`S15, S11, S16, S17`) so far.  
> **4-subject screening metrics must NOT be treated as equivalent to 18-subject LOSO means.**

### 1. Summary Comparison (Strictly Causal, From-Scratch LOSO)

| Experiment | Scope | CAR Mode | Spatial | Bands | Best Val | `T1` (5s) | `Leaky` (5s) | `Sticky` (5s) | Cov | FSw/m | `10s` | `20s` |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **EXP-54 Arm A** | **18 subj (full)** | `64ch_then_select` | `9ch` | `erp_alpha` | 62.45% | **60.60%** | **66.54%** | **69.69%** | 61.69% | 1.17 | **64.75%** | **70.53%** |
| **EXP-54 Arm A** *(subset)* | 4 subj (`S15,S11,S16,S17`) | `64ch_then_select` | `9ch` | `erp_alpha` | — | 60.03% | — | 68.13% | 62.20% | — | — | — |
| **EXP-54 Arm C** *(provisional)* | **4 subj (`S15,S11,S16,S17`)** | `none` | `9ch` | `erp_alpha` | 58.92% | **59.36%** | **63.57%** | **68.46%** | 56.96% | 1.00 | **61.75%** | **68.34%** |
| EXP-54 Arm B *(rejected)* | 4 subj | `6ch_car` | `9ch` | `erp_alpha` | 53.58% | 52.54% | 53.48% | 58.65% | 21.40% | 0.40 | 51.67% | 52.08% |
| EXP-55 Arm C *(rejected)* | 4 subj | `none` | `13ch` | `erp_alpha` | 60.13% | 57.07% | 60.89% | 66.25% | 55.02% | 1.04 | 58.25% | 62.08% |
| EXP-56 Arm C *(rejected)* | 4 subj | `none` | `9ch` | `four_band` | 59.76% | 57.97% | 62.35% | 68.00% | 58.30% | 1.11 | 60.50% | 67.09% |

*Note: `EXP-57` (fusion ablation) has a dry-run validation script (`scripts/experiments/prepare_exp57_fusion.py`) and has NOT been executed on Kaggle.*

### 2. Negative Controls (EEG-Specificity Proof)

| Experiment | `ctrl_zero_eeg` | `ctrl_shuf_eeg` | `ctrl_swap_ab` | `ctrl_mismatched_trial` |
|---|---:|---:|---:|---:|
| **EXP-54 Arm A (18 subj)** | 49.14% | 50.21% | 39.92% | 49.85% |
| **EXP-54 Arm C (4 subj)** | 47.67% | 49.88% | 40.75% | 49.46% |
| **EXP-56 Arm C (4 subj)** | 50.67% | 49.63% | 42.59% | 49.71% |

All zero-EEG, shuffled-EEG-time, and mismatched-trial controls sit at ~50% chance, confirming zero label/metadata/audio-only leakage.

### 3. Per-Subject Results

#### EXP-54 Arm A (`64ch_then_select`, all 18 DTU subjects)
| Subject | `T1` (5s) | `Sticky` (5s) | `Sticky Cov` | `MM` |
|---|---:|---:|---:|---:|
| S1 | 62.1% | 72.4% | 66.9% | 50.5% |
| S2 | 65.2% | 74.2% | 67.9% | 49.8% |
| S3 | 60.8% | 66.2% | 60.4% | 52.2% |
| S4 | 62.0% | 71.0% | 63.8% | 49.7% |
| S5 | 57.8% | 61.7% | 51.6% | 46.3% |
| S6 | 55.6% | 58.6% | 52.2% | 48.8% |
| S7 | 64.2% | 79.0% | 63.7% | 47.7% |
| S8 | 61.0% | 73.2% | 65.5% | 49.7% |
| S9 | 58.5% | 64.3% | 57.8% | 49.2% |
| S10 | 57.6% | 72.4% | 60.0% | 49.8% |
| S11 | 50.5% | 51.8% | 48.9% | 49.8% |
| S12 | 55.7% | 61.4% | 55.8% | 51.3% |
| S13 | 64.5% | 78.0% | 68.9% | 53.2% |
| S14 | 63.3% | 75.3% | 68.3% | 50.3% |
| S15 | 69.7% | 82.0% | 74.0% | 49.0% |
| S16 | 60.4% | 70.4% | 61.5% | 50.8% |
| S17 | 59.5% | 68.3% | 64.4% | 48.3% |
| S18 | 62.6% | 74.1% | 58.9% | 50.7% |

#### EXP-54 Arm C (`none`, 4-subject screen)
| Subject | `T1` (5s) | `Sticky` (5s) | `Sticky Cov` | `MM` |
|---|---:|---:|---:|---:|
| S15 | 67.2% | 80.9% | 68.7% | 48.0% |
| S11 | 58.0% | 65.6% | 56.6% | 49.8% |
| S16 | 55.0% | 62.8% | 51.4% | 49.8% |
| S17 | 57.2% | 64.5% | 51.1% | 50.2% |

---

## D. Limitations & Unresolved Gaps

1. **64-ch CAR vs. Pure 6-Physical-Channel Gap:** `EXP-54 Arm A` (`64ch_then_select`) uses 64 scalp channels to compute CAR before selecting the 6 target channels. `EXP-54 Arm C` (`car_mode="none"`) removes all 64-ch dependence and achieved parity on the 4-subject screen (`Sticky 68.46%` vs `68.13%`), **but has not yet been run across all 18 subjects**.
2. **Cross-Subject Variance:** Zero-shot 5s accuracy (`T1`) ranges from `50.5%` (`S11`) to `69.7%` (`S15`) in `EXP-54 Arm A`, showing strong subject-specific variance and a clear ceiling around ~60–61% zero-shot 5s without richer acoustic/competitive evidence or sequential state inference.
3. **Cross-Session & Hardware Validation Status:** All Phase 2 results are on the DTU single-session 64-channel dataset downselected to 6 channels. Cross-session generalization (e.g., KUL or multi-day recordings) and live 6-channel wearable hardware validation remain unverified.
4. **Electrode Mapping Uncertainty:** Physical montage mapping to `["FT7", "T7", "TP7", "FT8", "T8", "TP8"]` and hardware reference/ground configuration on the target wearable device are not yet experimentally confirmed.
5. **Decision Window & Latency:** 5s sliding windows with `StickyHysteresisGate` achieve ~68.5–69.7% sticky accuracy at ~57–62% coverage, leaving ~38–43% uncertain/abstained windows and requiring multi-second accumulation for high accuracy (`20s = 70.53%`).

---

## E. Reproduction Instructions

### 1. Local CPU Integrity & Causality Verification (Safe to run locally)
```bash
pytest tests/test_phase2_causal_loso_runner.py tests/test_phase2_realtime_remediation.py -v
```

### 2. Full 18-Subject Reproduction on Kaggle (`2x Tesla T4`)

**Best Validated 18-Subject Model (`EXP-54 Arm A`):**
```bash
PYTHONUNBUFFERED=1 python scripts/experiments/run_phase2_causal_loso.py \
  --exp-name exp54_armA_64ch_then_select \
  --eeg-root /kaggle/input/datasets/lokeshgile/dtu-eeg-raw \
  --audio-root /kaggle/input/datasets/lokeshgile/eeg-audio \
  --output-root /kaggle/working/eeg_testing_outputs/phase2 \
  --car-mode 64ch_then_select \
  --spatial-mode raw_plus_bilateral_9ch \
  --band-preset erp_alpha \
  --fusion-strategy learned_weights \
  --folds all
```

**Best Provisional 6-Physical-Channel Candidate (`EXP-54 Arm C`, 18-subject confirmation):**
```bash
PYTHONUNBUFFERED=1 python scripts/experiments/run_phase2_causal_loso.py \
  --exp-name exp54_armC_none_18subj \
  --eeg-root /kaggle/input/datasets/lokeshgile/dtu-eeg-raw \
  --audio-root /kaggle/input/datasets/lokeshgile/eeg-audio \
  --output-root /kaggle/working/eeg_testing_outputs/phase2 \
  --car-mode none \
  --spatial-mode raw_plus_bilateral_9ch \
  --band-preset erp_alpha \
  --fusion-strategy learned_weights \
  --folds all
```
