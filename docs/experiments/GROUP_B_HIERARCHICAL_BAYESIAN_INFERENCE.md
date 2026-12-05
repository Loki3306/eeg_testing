# Experiment Spec — Group B: Hierarchical Attention-State Inference

**Priority:** 2 (Implement Second; zero GPU retraining required)  
**Branch From:** `best/6ch-aad-current-best` (or Group A branch if Group A wins) -> e.g. `exp/group-b-bayesian-inference`  
**Status:** Approved for implementation (do not start until roadmap is approved)

---

## 1. Research Questions Answered

1. **Can existing model outputs be used as evidence inputs?** Yes — `SiameseCrossModalScoringHead` outputs per-window scalar decision margins `delta(t) = l_a(t) - l_b(t)` every `0.5s` (or `2.0s` hop), which map directly to calibrated frame log-likelihood ratios `LLR_eeg(t)`.
2. **Can the Bayesian/HMM component operate without retraining the neural network?** Yes — 100% decoupled post-encoder inference layer operating on saved out-of-fold LOSO logits (`delta(t)` + `SignalQualityMonitor` artifact flags).
3. **Is alpha genuinely useful after controlling for speech tracking?** Testable directly as an ablation (`B2`): compute causal 6-ch posterior/temporal alpha lateralization index `(P_left_alpha - P_right_alpha) / (P_left_alpha + P_right_alpha)` on the same 5s windows and test whether adding it to `LLR_eeg(t)` improves out-of-fold AUROC/accuracy beyond `delta(t)` alone.
4. **Does temporal smoothing improve real attention-switch detection?** Evaluated explicitly by concatenating DTU trials with alternating attended targets (`A -> B` at known switch timestamps `t_switch`) and measuring both **switch-detection latency (seconds)** and **false-switch rate (`/min`)**.
5. **Added decision latency:** `< 0.5 ms` per 500ms step on CPU; expected *reduction* in switch-detection delay compared to `StickyHysteresisGate` (which currently requires multi-second sustained threshold crossing).
6. **False-switch and coverage trade-offs:** Tracked via full coverage-vs-accuracy and FSw/m-vs-switch-latency Pareto curves across confidence thresholds `P(state | y_{1:t}) >= tau_abstain`.

---

## 2. Experiment Design (14-Point Specification)

1. **Hypothesis:** Replacing the heuristic `StickyHysteresisGate` with a causal 2-state Bayesian Hidden Markov Model (`S_t in {A, B}`) with temperature-calibrated emission likelihoods (`P(delta_t | S_t)`) and an explicit uncertainty/abstention threshold (`max_k P(S_t = k | y_{1:t}) < tau`) improves selective accuracy at matched coverage (or increases coverage at matched accuracy) and detects genuine attention switches faster.
2. **Architecture / Algorithm Change:**
   - **2-State Causal HMM Filter:**
     - Transition matrix: `P(S_t = S_{t-1}) = 1 - p_switch`, `P(S_t != S_{t-1}) = p_switch` (with `p_switch` calibrated on training-fold dwell times, never test-subject tuned).
     - Emission likelihood: Platt/temperature-scaled logistic likelihood `log P(delta_t | A) - log P(delta_t | B) = alpha * delta_t` fitted strictly on training-fold validation logits (`P0-01`).
     - Artifact gating: When `SignalQualityMonitor` flags an artifact (`is_valid=False`), emission likelihood is flattened (`LLR_t = 0`), preserving the prior state without corrupting the posterior.
     - Abstention: Output `ABSTAIN` when `max(P_A, P_B) < tau` (swept for `tau in {0.60, 0.70, 0.80, 0.90}`).
   - **Multimodal Ready Interface:** `step(llr_eeg, llr_gaze=0.0, eeg_valid=True, gaze_conf=0.0)` so Group B becomes the exact fusion engine for Gaze-AAD.
3. **Files to Create / Modify (on new branch):**
   - Create `src/selective_aad/bayesian_state_filter.py` (`BayesianAttentionStateFilter`).
   - Create `scripts/experiments/eval_group_b_inference.py` (loads saved per-fold LOSO logits + runs static-trial and synthetic-switch benchmarks).
   - Create `tests/test_bayesian_state_filter.py` (causality, artifact-hold, switch-response, and gaze-fusion boundary unit tests).
4. **Existing Components Reused:** `StickyHysteresisGate` & `SignalQualityMonitor` (`src/selective_aad/temporal_gate.py`), `calculate_selective_metrics` & `compute_temporal_stability_metrics` (`src/selective_aad/metrics.py`).
5. **Training Requirements:** **None for neural network**; logistic temperature `alpha` fitted strictly per-fold on training-subjects' validation logits.
6. **Data Requirements:** Saved out-of-fold LOSO window logits from `EXP-54 Arm C` / `EXP-54 Arm A` (or Group A if Group A wins).
7. **Evaluation Protocol:** Strict out-of-fold LOSO evaluation comparing `BayesianAttentionStateFilter` vs `StickyHysteresisGate` on: (a) steady-state selective accuracy vs coverage, (b) false switches/min, and (c) concatenated `A <-> B` switch latency.
8. **Negative Controls:** Run the Bayesian filter on `ctrl_zero_eeg`, `ctrl_shuf_eeg`, and `ctrl_mismatched_trial` logits — verify posterior stays near `0.5` / `ABSTAIN` (no spurious high-confidence drift).
9. **Ablations:**
   - **B1:** HMM Bayesian filter on frozen `delta(t)` vs `StickyHysteresisGate`.
   - **B2:** HMM Bayesian filter + 6-ch alpha lateralization index vs `B1` (tests whether alpha adds independent signal).
10. **Expected Compute Cost:** **0 GPU hours** (CPU only).
11. **Estimated Runtime:** `< 5 minutes` locally on CPU for all 18 folds.
12. **Success Criteria:** `>= +1.5 pp` selective accuracy at matched coverage (`~57–62%`), OR `>= +5.0 pp` coverage at matched accuracy (`~68.5–69.7%`), AND faster/cleaner switch response on concatenated switch trials with `FSw/m <= 1.0`.
13. **Failure / Stop Criteria:** If `B1` does not beat `StickyHysteresisGate` on the accuracy–coverage Pareto frontier or switch latency, retain `StickyHysteresisGate` for EEG-only and keep `BayesianAttentionStateFilter` solely as a clean multimodal fusion template for Gaze-AAD.
14. **Deliverables:** `src/selective_aad/bayesian_state_filter.py`, unit tests, and `docs/experiments/GROUP_B_RESULTS.md`.
