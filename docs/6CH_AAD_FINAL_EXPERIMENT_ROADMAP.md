# 6-Channel AAD Final Experiment Roadmap & Gaze-AAD Transition Plan

**Baseline Reference:** `best/6ch-aad-current-best` (`bc9f9ac` / tag `v2.0-6ch-aad-frozen-code`, manifest: `docs/6CH_AAD_BEST_MODEL.md`).  
**Objective:** Finish the 6-channel EEG AAD phase cleanly with a time-bounded, high-leverage set of experiments, then transition to **gaze-based & multimodal AAD** without dragging an unstable experimental codebase forward.

---

## 1. Executive Summary & Decisions

We grouped the 10 literature directions into 3 coherent experiment groups and applied strict time, compute, and hardware-readiness constraints:

| Group | Combines | Decision | Priority | Compute Cost |
|---|---|---|---|---|
| **Group A** | Competitive attended-vs-ignored tracking + event-informed acoustic features + null-calibrated EEG–speech coupling | **IMPLEMENT** | **1 (First)** | 4-subj screen (~12 min) -> 18-subj LOSO (~50 min) on `2x T4` |
| **Group B** | Multi-timescale decoding + latent attention-state dynamics (HMM/Bayesian) + confidence calibration + abstention + optional alpha evidence | **IMPLEMENT** | **2 (Second)** | **~0 GPU training** (operates on frozen Group A / baseline window logits; CPU <2 min) |
| **Group C** | Bilateral opponent features + session-aware neural alignment + lightweight calibration | **DEFER** | **3 (Optional)** | Deferred until physical electrode mapping (`FT7/T7/TP7`, `FT8/T8/TP8`) & reference are verified |

**Why this order:**  
1. **Group A** attacks the core bottleneck (`~60%` zero-shot 5s accuracy) by improving the *neural evidence* itself (competitive speaker contrast + acoustic onset/flux + null calibration).  
2. **Group B** wraps a lightweight, modular Bayesian/HMM sequential inference layer around frozen neural logits — improving decision stability, switch responsiveness, and abstention **without retraining the neural backbone**, and **directly transfers** to EEG + Gaze fusion.  
3. **Group C** is deferred because `EXP-55` (`13ch`) already showed extra spatial linear combinations overfit (`T1 -2.29 pp`), and our physical wearable montage/reference is not yet confirmed.

---

## 2. Prioritization Matrix (All 10 Dimensions)

### Group A: Competitive and Event-Informed Neural Tracking
- **Expected value:** Directly addresses the ~60% zero-shot 5s ceiling by replacing independent Siamese envelope scoring with explicit competitive evidence (attended vs. ignored) and richer acoustic event cues (broadband/subband envelope + onset + spectral flux + delta/theta modulation).
- **Scientific rationale:** Human auditory cortex exhibits asymmetric neural tracking of attended vs. ignored speech (Zion Golumbic et al., 2013; O'Sullivan et al., 2015), and cortical responses phase-lock strongly to acoustic edges/onsets and spectral flux (Oganian & Chang, 2019), not just smooth amplitude envelopes. Null-calibrated coupling (comparing real EEG–audio alignment against time-shifted/mismatched nulls) suppresses non-specific arousal/noise correlations.
- **Novelty:** Competitive Siamese/contrastive AAD (e.g., Deckers et al.; Thornton et al.) and onset/flux TRFs exist in 64-ch literature; combining **causal left-padded 6-ch Conformer**, **minimal event-informed Gammatone features (onset + flux)**, and **null-calibrated scoring** under strict from-scratch LOSO is targeted and testable.
- **Implementation effort:** **Medium** (extend `extract_causal_gammatone_17ch` with spectral flux / modulation, add competitive margin/null-calibrated loss in `CausalSixChannelNeuroConformer`, keep EEG encoder frozen/unchanged in structure).
- **GPU cost:** **Low–Medium** (~12 min 4-subj screen + ~50 min 18-subj confirmation on Kaggle `2x T4`; at most 2–3 runs total).
- **Data requirements:** Existing DTU 18-subject dataset (`dtu-eeg-raw` + `eeg-audio`), using existing warm EEG causal caches.
- **Expected latency impact:** **Negligible (<1 ms)** — audio feature extraction runs causally at 64 Hz; model forward pass remains single-pass 5s window at 32 Hz.
- **Risk:** Extra audio channels could overfit if unregularized; mitigated by testing minimal feature additions (`+flux` only vs `+delta/theta`) and strict 4-subj -> 18-subj gating.
- **Reusability for Gaze-AAD:** **High** — produces cleaner, better-calibrated EEG log-likelihood ratios (`LLR_eeg`) that feed directly into multimodal EEG + Gaze fusion.
- **Decision:** **IMPLEMENT (Priority 1).**

### Group B: Hierarchical Attention-State Inference
- **Expected value:** Addresses the ~38–43% abstention rate and multi-second decision lag of `StickyHysteresisGate` by replacing ad-hoc fixed thresholds with principled Bayesian / 2-state HMM filtering, multi-timescale evidence accumulation, and calibrated confidence/abstention.
- **Scientific rationale:** Auditory attention switches follow sparse Markovian state dynamics (dwell times of tens of seconds), while instantaneous 1–5s neural correlations are noisy. Sequential Bayesian/HMM decoding (Miran et al., 2018; Kuruvila et al.) optimally integrates noisy frame/window likelihoods without hiding genuine switches via runaway hysteresis. Posterior alpha lateralization/power provides an orthogonal arousal/spatial-attention prior if statistically predictive beyond speech tracking.
- **Novelty:** Replacing heuristic `StickyHysteresisGate` with a **calibrated Bayesian/HMM state filter** driven by frozen `CausalSixChannelNeuroConformer` logits (and testing whether 6-ch alpha lateralization adds independent information) is lightweight and directly deployable.
- **Implementation effort:** **Low** (pure Python/NumPy/SciPy module under `src/selective_aad/`, operating on saved per-window logits from `EXP-54` or Group A).
- **GPU cost:** **Zero** (offline/CPU evaluation on saved window logits in <2 minutes; no neural retraining required).
- **Data requirements:** Existing DTU LOSO window-level outputs + synthetic switch concatenation / KUL-style switch stress tests on DTU trials.
- **Expected latency impact:** **Zero to +0.5s** (faster switch detection at lower false-switch rate for the same coverage).
- **Risk:** Could hide slow response on real attention switches if transition probability `p_switch` is tuned too low; mitigated by explicit switch-latency evaluation on concatenated trial-switch sequences.
- **Reusability for Gaze-AAD:** **Very High** — a Bayesian state filter naturally fuses `LLR_eeg(t)` + `LLR_gaze(t)` as conditionally independent log-likelihoods at every timestep!
- **Decision:** **IMPLEMENT (Priority 2).**

### Group C: Bilateral and Session-Aware Adaptation
- **Expected value:** Aims to reduce cross-subject/cross-session variance (`S11=50.5%` vs `S15=69.7%`) via learned spatial projections or lightweight per-session calibration.
- **Scientific rationale:** Hemispheric asymmetry and impedance differences shift channel gains across sessions/subjects; `SpatialEEGAdapter` (Exp 44) showed few-shot calibration helps when target-subject data exists.
- **Novelty:** Incremental over existing `SpatialEEGAdapter` (`src/models/spatial_adapter.py`) and `SpatialDifference6Ch` (`EXP-55`).
- **Implementation effort:** **Medium**.
- **GPU cost:** **Medium** (~50 min per 18-subj sweep).
- **Data requirements:** Requires **unseen hardware / multi-session recordings** and verified physical electrode positions (`FT7/T7/TP7`, `FT8/T8/TP8`) + reference topology.
- **Expected latency impact:** Negligible.
- **Risk:** **High risk of wasted effort** before hardware montage is verified; `EXP-55` (`13ch`) already showed extra spatial complexity degrades zero-shot LOSO.
- **Reusability for Gaze-AAD:** Low–Medium (hardware-specific).
- **Decision:** **DEFER** until wearable electrode mapping and hardware reference are verified.

---

## 3. Evaluation Methodology, Controls & Stop Criteria

All experiments must preserve:
1. **Strict Subject-Independent 18-Fold LOSO (`P0-01`):** `checkpoint_path=None` (from-scratch per fold), zero held-out subject data in training or normalization stats.
2. **2-Stage Gating:** Screen on the 4-subject benchmark (`S15, S11, S16, S17`, ~11–12 min on Kaggle `2x T4`) before promoting to full 18-subject LOSO (`--folds all`, ~50 min).
3. **Mandatory Negative Controls:** `ctrl_zero_eeg`, `ctrl_shuf_eeg`, `ctrl_swap_ab`, `ctrl_mismatched_trial` (plus time-shifted EEG/audio null where applicable). All non-swap controls must remain near `50%` (`47%–53%`).
4. **Global Stop Criteria:**
   - **Group A Stop Criterion:** If competitive/event-informed tracking does not beat the `EXP-54 Arm C` 4-subject screen (`T1 >= 59.36%`, `Sticky >= 68.46%`) by **at least +1.5 pp on `T1` or `Sticky`** with clean negative controls within 2 controlled ablations, **stop** neural architecture/audio feature iteration and freeze `EXP-54`.
   - **Group B Stop Criterion:** If Bayesian/HMM sequential inference does not improve `Sticky` accuracy by **>= +1.5 pp at matched coverage** OR improve coverage by **>= +5.0 pp at matched accuracy** (and reduce switch-detection lag) over `StickyHysteresisGate`, keep `StickyHysteresisGate` and move directly to Gaze-AAD.
   - **No-Tuning Rule:** Never tune hyperparameters solely to raise `best_val_acc` when unseen-subject `T1` or `20s` drops (as observed in `EXP-55` and `EXP-56`).

---

## 4. Time & Compute Budget

| Phase | Engineering Effort | Kaggle GPU Runs | Wall-Clock Runtime |
|---|---|---|---|
| **Pre-check (Optional)** | 0 hours (already implemented) | 1 × 18-subj `EXP-54 Arm C` (`none`, `all`) to confirm 18-subj pure 6-ch baseline | ~50 min (`2x T4`) |
| **Group A** | ~1–1.5 days | 1–2 × 4-subj screens + 1 × 18-subj confirmation (if screen passes) | ~1.2 hours GPU total |
| **Group B** | ~1 day | **0 GPU training runs** (CPU evaluation on saved fold logits) | <5 min CPU |
| **Total Remaining 6-Ch Budget** | **~2–2.5 days** | **Max 3–4 Kaggle runs** | **~2.0–2.5 hours GPU** |

---

## 5. Gaze-Based AAD Integration Readiness

To transition cleanly to multimodal EEG + Gaze AAD without contaminating the EEG baseline:

### Reusable Components from `best/6ch-aad-current-best`
1. `CausalStreamingPreprocessor6Ch` + `CausalRunningNormalizer`: standalone 6-ch EEG front-end.
2. `CausalSixChannelNeuroConformer.encode_eeg()` + `CausalAudioEncoder` + `SiameseCrossModalScoringHead`: produces calibrated per-window EEG log-likelihood evidence `s_eeg(t) = l_a(t) - l_b(t)`.
3. Group B's `BayesianAttentionStateFilter` (once implemented): directly accepts `LLR_total(t) = LLR_eeg(t) + LLR_gaze(t)` with modality reliability weights.

### Required Architecture Boundaries
```
[6-Ch EEG] --> CausalEEGStream ---------> LLR_eeg(t)  --\
                                                          +--> [Bayesian / Multimodal Fusion] --> Decision + Confidence + Abstain
[Gaze/Eye] --> GazeFeatureExtractor ----> LLR_gaze(t) --/          (with modality dropout & missing-gaze fallback)
```
- **Strict Modality Isolation:** EEG-only evaluation must run with gaze tensors physically absent (or zeroed behind a verified boundary), never sharing normalization statistics or cross-modal parameters that leak gaze into EEG-only metrics.
- **Independent Ablation Support:** The multimodal interface must expose `mode in {"eeg_only", "gaze_only", "eeg_plus_gaze"}`, plus gaze confidence / dropout (`gaze_conf in [0, 1]`) so missing/occluded gaze gracefully degrades to `eeg_only`.
- **Unresolved Dependencies:** Synchronization protocol between 512 Hz EEG and eye-tracker timestamps, audio-source spatial coordinate mapping (`azimuth_A`, `azimuth_B`), and gaze-confidence/saccade-suppression thresholds.
