# Experiment Spec — Group A: Competitive & Event-Informed Neural Tracking

**Priority:** 1 (Implement First)  
**Branch From:** `best/6ch-aad-current-best` (`bc9f9ac`) -> e.g. `exp/group-a-competitive-tracking`  
**Status:** Approved for implementation (do not start until roadmap is approved)

---

## 1. Research Questions Answered

1. **Already implemented in repository:**
   - Causal 17-ch Gammatone extractor (`1 broadband + 8 ERB envelopes + 8 half-wave rectified onsets`) in `extract_causal_gammatone_17ch` (`scripts/experiments/run_phase2_causal_loso.py`).
   - Shared `CausalSixChannelNeuroConformer` EEG encoder (`raw_plus_bilateral_9ch` + `erp_alpha` + `CausalConformerBlock x 2`), `CausalPhysiologicalCrossAttention`, and `SiameseCrossModalScoringHead`.
   - Negative controls (`zero_eeg`, `shuf_eeg_time`, `swap_ab`, `mismatched_trial`) and strict LOSO guard (`P0-01`).
2. **Requires new code:**
   - Minimal event-informed acoustic features: causal **spectral flux** across the 8 ERB bands (+1 channel, or +1 broadband flux) and optional **delta/theta modulation envelope** (2–8 Hz vs 0.5–4 Hz), kept strictly causal (`sosfilt`).
   - **Competitive + Null-Calibrated Contrastive Loss:** Explicit margin between `(EEG, Audio_attended)` vs `(EEG, Audio_ignored)` AND vs `(EEG, Audio_null_shifted)` (time-shifted or batch-mismatched trial audio) so the decoder suppresses non-specific arousal/noise correlations.
3. **Reuses existing audio pipeline?** Yes — extends `extract_causal_gammatone_17ch` with new cache version tag (`_causal19ch_v1.npy`), leaving `_causal17ch_v1.npy` and all EEG causal caches (`eeg_causal_64hz`) untouched.
4. **Evaluated on existing DTU data?** Yes — 18-subject DTU dataset (`dtu-eeg-raw` + `eeg-audio`), 4-subject screen (`S15, S11, S16, S17`) first, then 18-subject LOSO.
5. **Smallest falsifying experiment:** Add causal spectral flux (`+1 ch`, `17 -> 18 ch`) + competitive null-calibrated margin term on the 4-subject screen (`S15, S11, S16, S17`) using `car_mode="none"`, `raw_plus_bilateral_9ch`, `erp_alpha`.
6. **Meaningful improvement:** `>= +1.5 pp` on `tier1_zero_shot_5s` (`>= 60.86%`) or `sticky_5s` (`>= 69.96%`) over `EXP-54 Arm C` on the 4-subject screen, with all negative controls at ~50% chance.

---

## 2. Experiment Design (14-Point Specification)

1. **Hypothesis:** Replacing independent Siamese scoring with competitive attended-vs-ignored + null-calibrated coupling on event-informed acoustic features (Gammatone envelopes + onset + causal spectral flux) improves unseen-subject 5s AAD accuracy by forcing the EEG–audio cross-attention to track acoustic edges rather than shared low-frequency power.
2. **Architecture / Algorithm Change:**
   - **Audio (`17 -> 18 ch`):** Append causal L2/L1 spectral flux across the 8 ERB bands: `flux(t) = sum_b max(0, ya_c[b, t] - ya_c[b, t-1])` (or 8-band flux if tested in ablation 2, keeping minimal `18 ch` first).
   - **Scoring & Loss:** Compute `l_att`, `l_ign`, and `l_null` (from circularly time-shifted `>= 10s` or batch-permuted audio `audio_null`), and train with:
     `L = L_margin(l_att - l_ign) + lambda_null * L_margin(l_att - l_null)` (`lambda_null = 0.25`).
   - **EEG Encoder:** Unchanged (`raw_plus_bilateral_9ch`, `erp_alpha`, `learned_weights`, `d_model=64`) to isolate the effect of competitive + event-informed tracking.
3. **Files to Create / Modify (on new branch):**
   - Create `src/audio/causal_event_features.py` (causal Gammatone + onset + spectral flux).
   - Create `scripts/experiments/run_group_a_loso.py` (extends `run_phase2_causal_loso.py` without touching the frozen runner).
   - Compare against existing `src/evaluation/ridge_baseline.py` (Ridge / CCA / forward TRF numbers).
4. **Existing Components Reused:** `CausalStreamingPreprocessor6Ch`, `SixChannelFeatureEncoder`, `CausalConformerBlock`, `CausalPhysiologicalCrossAttention`, `SiameseCrossModalScoringHead`, `StickyHysteresisGate`, `validate_strict_loso_config`, `negative_controls.py`.
5. **Training Requirements:** From-scratch per-fold (`checkpoint_path=None`), `12` epochs, `patience=5`, `batch_size=512`, `lr=1.2e-4`, `weight_decay=5e-2`, `seed=44`, AMP with FP32 Sinc kernels.
6. **Data Requirements:** Existing DTU `dtu-eeg-raw` + `eeg-audio` on Kaggle (reuses warm `eeg_causal_64hz` cache).
7. **Evaluation Protocol:** Strict 4-subject screen (`S15, S11, S16, S17`) -> if passed, full 18-subject LOSO (`--folds all`). Report `T1 (5s)`, `Leaky (5s)`, `Sticky (5s)`, `Cov`, `FSw/m`, `10s`, `20s`, and per-subject table.
8. **Negative Controls:** `ctrl_zero_eeg`, `ctrl_shuf_eeg`, `ctrl_swap_ab`, `ctrl_mismatched_trial`, plus `ctrl_time_shift_10s` (audio shifted by 10s).
9. **Ablations (Max 2 runs on 4-subj screen):**
   - **A1:** `17ch` baseline audio + competitive null-calibrated loss (`lambda_null=0.25`) — isolates competitive/null loss.
   - **A2:** `18ch` (`+causal spectral flux`) + competitive null-calibrated loss — isolates event-informed flux feature.
10. **Expected Compute Cost:** Kaggle `2x Tesla T4` (free tier).
11. **Estimated Runtime:** ~12 min per 4-subj screen (~24 min for A1+A2) + ~50 min if promoted to 18-subj LOSO.
12. **Success Criteria:** `>= +1.5 pp` over `EXP-54 Arm C` (`T1 >= 60.86%` or `Sticky >= 69.96%` on 4-subj screen; if promoted to 18-subj, beats `EXP-54 Arm A` `T1=60.60%` / `Sticky=69.69%` without 64-ch CAR) and all null controls in `47%–53%`.
13. **Failure / Stop Criteria:** If neither A1 nor A2 beats `EXP-54 Arm C` by `>= +1.5 pp` on the 4-subject screen, **stop Group A immediately** (do not add phonetic/word onsets or larger Transformers).
14. **Deliverables:** `docs/experiments/GROUP_A_RESULTS.md` + per-subject CSV/JSON from Kaggle + saved per-window logits (`logits_<sid>.npz`) for Group B.
