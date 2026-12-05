# Final Implementation Specification & File-Change Plan: Group A1, Group A2, and Group B

**Parent Frozen Baseline:** `best/6ch-aad-current-best` (`ad4d896`, code tag `v2.0-6ch-aad-frozen-code` at `bc9f9ac`)  
**Active Experimental Branch:** `exp/group-a1-competitive-tracking`  
**Status:** Specification & File-Change Plan for Review (**NO training or GPU runs launched**)

---

## 0. Audit Findings from the Frozen Codebase (`bc9f9ac`)

Before specifying changes, inspecting `scripts/experiments/run_phase2_causal_loso.py` and `src/models/neuro_conformer.py` revealed three concrete facts that govern this design:

1. **Modality Separation in Frozen Baseline (`EXP-54`):**
   - `EEG` input is strictly `(B, 6, T)` (`["FT7", "T7", "TP7", "FT8", "T8", "TP8"]` at `64 Hz`), mapped to `9` EEG spatial channels (`raw_plus_bilateral_9ch`) inside `SixChannelFeatureEncoder`. **Zero acoustic features enter the EEG encoder.**
   - `Audio` input in `EXP-54` (`extract_causal_gammatone_17ch`, lines 225–227) is `(B, 17, T)` at `64 Hz`, consisting of **`1` broadband envelope + `8` ERB subband envelopes + `8` half-wave rectified subband onsets**, encoded separately by `CausalAudioEncoder`.
2. **Why `EXP-54` Scoring Is Non-Competitive:**
   - `SiameseCrossModalScoringHead` scores stream A (`score_stream(zca, za)`) and stream B (`score_stream(zcb, zb)`) **completely independently** with identical weights and no null anchor. It cannot residualize shared acoustic co-modulation between competing speakers, distinguish attended vs. ignored lag profiles, or detect when EEG supports *neither* speaker.
   - Minor causality cleanup: `SiameseCrossModalScoringHead.salience_net` used `Conv1d(k=3, padding=1)` (+1 token = 31.25 ms intra-window lookahead); in `A1` we use strictly causal left-padding `(2, 0)`.
3. **Logit Persistence Gap for Group B:**
   - `run_phase2_causal_loso.py` (lines 503–512) wrote only scalar summaries (`fold_<sid>.json`) and did **not** save per-window out-of-fold logits (`per_tr_m`) or fold checkpoints (`best_w`) to disk. Our new runner explicitly exports `logits_<sid>.npz` and `checkpoint_<sid>.pt` per fold so Group B runs 100% on CPU from saved out-of-fold logits.

---

## 1. Sub-Experiment A1: Competitive & Null-Calibrated Neural Tracking

### 1.1 Scope & Isolation
- **EEG Pathway (Unchanged):** `CausalStreamingPreprocessor6Ch` (`car_mode="none"`, `use_dc_blocker=True`) -> `X_eeg` `(B, 6, T)` -> `SixChannelFeatureEncoder(spatial_mode="raw_plus_bilateral_9ch", band_preset="erp_alpha", fusion_strategy="learned_weights")` -> `CausalConformerBlock x 2` -> `Z_E` `(B, 64, T')` (`T' = 160` at `32 Hz` for 5s window).
- **Audio Pathway (Unchanged from `EXP-54`):** Reuses the exact `17`-channel causal audio representation (`gammatone_causal_17ch`) and `CausalAudioEncoder` -> `Z_A, Z_B, Z_N` `(B, 64, T')`. **Zero acoustic features ever enter `X_eeg`.**
- **Isolated Change:** Replace independent `SiameseCrossModalScoringHead` + single margin loss with `CompetitiveNullCalibratedHead` + 3-term competitive/null-calibrated objective.

### 1.2 Architecture of `CompetitiveNullCalibratedHead`
Given `Z_E` `(B, D, T')` and candidate audio latents `Z_A, Z_B` `(B, D, T')` (plus null audio latent `Z_N` `(B, D, T')`):

1. **Competitive Co-Modulation Residualization:**
   For ordered pair $(u, v) \in \{(A, B), (B, A)\}$, remove instantaneous co-modulation shared with the competing speaker:
   $$\tilde{Z}_{u \perp v} = \hat{Z}_u - \sigma(\eta)\,\frac{\langle \hat{Z}_u, \hat{Z}_v \rangle_{T'}}{T'}\,\hat{Z}_v$$
   where $\hat{Z}$ denotes zero-mean unit-variance temporal normalization over $T'$, and $\sigma(\eta) \in (0, 1)$ is a learnable scalar (initialized so $\sigma(\eta_0) \approx 0.1$).
2. **Causal Multi-Lag Alignment Vector $\phi(Z_{E \leftarrow k}, U) \in \mathbb{R}^{2 D L}$ ($L=10$, $\tau \in \{0,\dots,9\}$ at 32 Hz = $0\text{–}281\text{ ms}$):**
   Concatenates causal salience-weighted correlation (`Conv1d(k=3)` left-padded `(2, 0)`) and unweighted correlation across lags $\tau \in [0, 9]$.
3. **Raw Neural-Coupling Score & Competitive Antisymmetric Margin:**
   - Candidate-specific raw coupling score:
     $$s_k = w_{\text{couple}}^\top \phi(Z_{E \leftarrow k}, \hat{Z}_k) \quad \text{for } k \in \{A, B, N\}$$
   - Competitive A-vs-B score:
     $$s_{\text{comp}}(A, B) = (s_A - s_B) + w_{\text{comp}}^\top \Big(\phi(Z_{E \leftarrow A}, \tilde{Z}_{A \perp B}) - \phi(Z_{E \leftarrow B}, \tilde{Z}_{B \perp A})\Big)$$
   - **Exact Antisymmetry:** $s_{\text{comp}}(B, A) = -s_{\text{comp}}(A, B)$ identically.
   - **Added Parameters:** `1,280 + 1 = 1,281` parameters (`+0.38%` over `340,092`).

### 1.3 Mathematical Objective & Inputs/Labels
For each 5s training window, candidate audio streams $(C_1, C_2)$ are randomly assigned (`50/50` swap) with label $y \in \{+1, -1\}$ ($y = +1 \implies C_1$ attended, $C_2$ ignored; $y = -1 \implies C_2$ attended, $C_1$ ignored). Let:
- $s_{\text{att}} = s_{C_1}$ if $y=+1$ else $s_{C_2}$
- $s_{\text{ign}} = s_{C_2}$ if $y=+1$ else $s_{C_1}$
- $\Delta_{\text{oriented}} = y \cdot s_{\text{comp}}(C_1, C_2)$
- $A_{\text{null}}$: constructed `50/50` per training sample from **(a) same-speaker time-shifted audio** (shifted by $\ge 10\text{ s}$ within the same trial, preserving speaker identity/timbre while breaking EEG alignment) and **(b) mismatched-trial audio** (from a different trial in the bank), producing $s_{\text{null}}$.

The total training objective is:
$$\mathcal{L} = \mathcal{L}_{\text{comp}}(\Delta_{\text{oriented}}) + \lambda_{\text{null}}\,\mathcal{L}_{\text{null}}(s_{\text{att}} - s_{\text{null}}) + \lambda_{\text{ign}}\,\mathcal{L}_{\text{ign}}(s_{\text{ign}} - s_{\text{null}})$$
with $m_{\text{comp}} = 0.35$, $m_{\text{null}} = 0.35$, $\tau = 0.5$, $\lambda_{\text{null}} = 0.30$, $\lambda_{\text{ign}} = 0.10$, $\epsilon_{\text{ign}} = 0.25$:
1. $\mathcal{L}_{\text{comp}}(\Delta_{\text{oriented}}) = w_f \cdot \tau \log\!\big(1 + \exp((m_{\text{comp}} - \Delta_{\text{oriented}})/\tau)\big)$, where $w_f = \text{clip}(1 - \sigma(\Delta_{\text{oriented}}/\tau), 0.15, 1.0)$ (exact `EXP-54` loss form for apples-to-apples gradient scale).
2. $\mathcal{L}_{\text{null}}(s_{\text{att}} - s_{\text{null}}) = \tau \log\!\big(1 + \exp((m_{\text{null}} - (s_{\text{att}} - s_{\text{null}}))/\tau)\big)$ (forces attended coupling strictly above speaker-matched/mismatched null).
3. $\mathcal{L}_{\text{ign}}(s_{\text{ign}} - s_{\text{null}}) = \max\!\big(0,\; |s_{\text{ign}} - s_{\text{null}}| - \epsilon_{\text{ign}}\big)^2$ (anchors ignored stream near null coupling).

**Inference Outputs Saved per Window:**
- `delta = s_comp(A, B)` (competitive A-vs-B log-evidence)
- `s_a, s_b, s_null` (individual stream scores + 10s-shifted null score)
- `q_couple = max(s_a, s_b) - s_null` (evidence that EEG reliably tracks *either* speaker vs. neither)

---

## 2. Sub-Experiment A2: Event-Informed Audio Features (Gated on Review / A1)

**Branching Policy:** Branched from `best/6ch-aad-current-best` (`exp/group-a2-event-audio`), building on `A1` **only if `A1` passes the 4-subject screening criteria** (or run on the frozen `EXP-54 Arm C` objective if `A1` fails and we explicitly authorize testing audio representation alone).

### 2.1 Strict Modality Separation
- **EEG Tensor:** Strictly `(B, 6, T)` (`["FT7", "T7", "TP7", "FT8", "T8", "TP8"]`). Runtime guard: `assert eeg.shape[1] == 6`.
- **Audio Tensor Only (`src/audio/causal_event_features.py` -> `CausalAudioEncoder(in_channels=C_aud)`):**
  Compare two clean acoustic representations against the `17ch` representation (`1 broadband + 8 ERB envelopes + 8 subband onsets`):
  1. **`envelope_only_9ch` (`C_aud = 9`):** `1` broadband envelope + `8` ERB subband envelopes (`<= 8 Hz` causal `sosfilt` + causal `CausalRunningNormalizer`), **without** onset or flux channels. Establishes the true envelope-only baseline.
  2. **`envelope_plus_events_20ch` (`C_aud = 20`):**
     - Channels `0..8`: `1` broadband + `8` ERB subband envelopes (`9 ch`)
     - Channels `9..16`: `8` half-wave rectified subband speech onsets $\max(0, y_b(t) - y_b(t-1))$ (`8 ch`)
     - Channel `17`: **Causal L2 Multi-Band Spectral Flux** $F_{\text{L2}}(t) = \sqrt{\sum_{b=1}^{8} \max(0, y_b(t) - y_b(t-1))^2 + 10^{-8}}$ (`1 ch`)
     - Channel `18`: **Causal Broadband Envelope Onset** $\max(0, \bar{y}(t) - \bar{y}(t-1))$ (`1 ch`)
     - Channel `19`: **Causal Syllabic Modulation Band (`2–8 Hz` bandpass SOS on broadband envelope)** (`1 ch`)
     All channels normalized strictly causally via `CausalRunningNormalizer(n_channels=C_aud)`.

### 2.2 Required Controls for A2
In addition to `zero_eeg` (**strict audio-only leakage test**: feeds all-zero EEG with real `20ch` audio A/B to prove `CausalAudioEncoder` cannot predict labels from audio statistics alone), `shuffled_eeg_time`, `swap_ab`, `mismatched_trial`, and `time_shift_10s`.

---

## 3. Group B Preparation: CPU-Only Sequential Bayesian Inference

**Zero Neural Retraining:** Operates strictly on saved out-of-fold `logits_<sid>.npz` archives on CPU.

### 3.1 Standardized Out-of-Fold Logit Schema (`logits_<sid>.npz`)
Exported per held-out subject `sid` at `0.5s` hop:
- `trial_ids`: `(N_win,)` integer trial index
- `delta`: `(N_win,)` competitive score $s_{\text{comp}}(A, B)$
- `s_a`, `s_b`, `s_null`: `(N_win,)` raw candidate & null coupling scores
- `alpha_lat`: `(N_win,)` causal 6-ch alpha (`8–13 Hz`) hemispheric lateralization `(P_L - P_R) / (P_L + P_R + eps)` computed on the 5s EEG window (for testing whether alpha adds value after controlling for speech tracking)
- `sq_valid`: `(N_win,)` boolean from `SignalQualityMonitor`
- `val_delta`, `val_labels`: training-fold validation margins (`idx % 10 == 0` on the 17 training subjects only!) used strictly to fit temperature/Platt calibration without touching the held-out subject (`P0-01` compliant).
- Control arrays: `ctrl_zero_delta`, `ctrl_shuf_delta`, `ctrl_mm_delta`, `ctrl_shift10s_delta`.

### 3.2 `BayesianAttentionStateFilter` (`src/selective_aad/bayesian_state_filter.py`)
- **Latent State:** $S_t \in \{A, B\}$ with symmetric Markov transition $P(S_t \neq S_{t-1}) = p_{\text{switch}}$.
- **Calibrated Modality Log-Likelihood Ratio (Gaze-AAD Ready):**
  $$\text{LLR}_{\text{EEG}}(t) = \begin{cases} 0, & \text{if } \neg\text{eeg\_valid}(t) \\ w_{\text{couple}}(t) \cdot \big(\beta_1 \Delta(t) + \beta_\alpha \text{alpha\_lat}(t)\big), & \text{otherwise} \end{cases}$$
  $$\text{LLR}_{\text{Combined}}(t) = \alpha(t)\,\text{LLR}_{\text{EEG}}(t) + \beta(t)\,\text{LLR}_{\text{Gaze}}(t)$$
  *(In EEG-only Phase 2, $\beta(t) = 0$, $\text{LLR}_{\text{Gaze}}(t) = 0$; calibration weights $(\beta_1, \beta_\alpha)$ are fitted strictly on `val_delta` of the 17 training subjects per fold).*
- **Posterior Recursion (Log-Odds Form):**
  $$L_t^{-} = \log\!\frac{p_{\text{stay}} e^{L_{t-1}^{+}} + p_{\text{switch}}}{p_{\text{switch}} e^{L_{t-1}^{+}} + p_{\text{stay}}}, \qquad L_t^{+} = L_t^{-} + \text{LLR}_{\text{Combined}}(t), \qquad P_t(A) = \sigma(L_t^{+})$$
- **Abstention & Confidence Policy:**
  - Confidence $c_t = \max(P_t(A), 1 - P_t(A)) \in [0.5, 1.0]$.
  - If $c_t < \tau_{\text{abstain}}$ (or coupling reliability $q_{\text{couple}}(t) < \tau_{\text{null}}$): output `ABSTAIN` (hold/neutral gain), else output $\arg\max_{k \in \{A,B\}} P_t(k)$.
- **Switch-Responsiveness Benchmark:** Evaluates both (1) static DTU trials (selective accuracy, coverage, `FSw/m`) and (2) concatenated alternating-attention trials (`Trial_i [Attend A] -> Trial_j [Attend B]` with inverted B-first orientation) to measure **switch-detection latency (s)** vs `StickyHysteresisGate`.

---

## 4. Acceptance, Screening & Stop Criteria

1. **Identical Paired Splits:** `S15, S11, S16, S17` (`seed=44`, fold-indexed deterministic seeds identical to `EXP-54 Arm C`).
2. **4-Subject Screening Gate (Permission to Run 18-Subject LOSO Only):**
   - Paired mean improvement of **`>= +1.50 pp`** on `tier1_zero_shot_5s` (`>= 60.86%`) **OR** `sticky_5s` (`>= 69.96%`) over `EXP-54 Arm C` (`59.36%` / `68.46%`), with positive delta on at least 3 of 4 subjects.
   - **Negative Controls Clean:** `ctrl_zero_eeg`, `ctrl_shuf_eeg`, `ctrl_mismatched_trial`, and `ctrl_time_shift_10s` all within `47.0%–53.0%`; `ctrl_swap_ab <= 44.0%`.
   - **No Stability/Coverage Regression:** `sticky_cov` does not drop by `> 2.0 pp` (must stay `>= 55.0%`) and `sticky_fsw` does not exceed `1.15 / min` (vs `1.00 / min` in `EXP-54 Arm C`).
3. **Full 18-Subject Confirmation Gate:**
   - A passing 4-subject screen **only authorizes running full 18-subject LOSO** (`--folds all`).
   - Final acceptance requires paired 18-subject improvement over 18-subject `EXP-54 Arm C` (`car_mode="none"`) with per-subject breakdown, paired Wilcoxon p-value, and clean 18-subject negative controls.
4. **Hard Stop Rule:** If `A1` fails screening, document the negative result and do not tune hyperparameters to chase validation accuracy. Same hard stop applies to `A2` and `Group B`.

---

## 5. Exact File-Change Plan (Zero Changes to Frozen Files)

All work happens on experimental branches (`exp/group-a1-competitive-tracking`, etc.). **Existing files (`run_phase2_causal_loso.py`, `src/models/neuro_conformer.py`, `src/preprocessing/*`, `checkpoints/*`) will NOT be modified.**

| Action | File Path | Purpose |
|---|---|---|
| **CREATE** | `src/models/experimental/competitive_scoring_head.py` | Strictly causal `CompetitiveNullCalibratedHead` + `compute_competitive_null_loss()` + exact antisymmetry & shape assertions |
| **CREATE** | `src/audio/causal_event_features.py` | Audio-only causal extractors (`envelope_only_9ch`, `frozen_17ch`, `envelope_plus_events_20ch` with L2 spectral flux + broadband onset + 2–8 Hz syllabic modulation); never touches EEG |
| **CREATE** | `scripts/experiments/negative_controls_extended.py` | Wraps existing `negative_controls.py` + adds deterministic `time_shift_10s` audio null control |
| **CREATE** | `scripts/experiments/run_group_a_loso.py` | Unified runner supporting `--mode {baseline_armC, a1_competitive, a2_env9, a2_event20}`, enforcing `assert eeg.shape[1] == 6`, running all 5 negative controls, and saving `fold_<sid>.json`, `logits_<sid>.npz` (with `val_delta` + `alpha_lat`), and `checkpoint_<sid>.pt` |
| **CREATE** | `src/selective_aad/bayesian_state_filter.py` | Decoupled CPU-only `BayesianAttentionStateFilter` (`LLR_EEG` + future `LLR_Gaze` interface, temperature calibration on training-fold `val_delta`, artifact hold, abstention) |
| **CREATE** | `scripts/experiments/eval_group_b_inference.py` | CPU-only evaluator comparing `BayesianAttentionStateFilter` (B1: speech-tracking only, B2: +alpha lateralization) vs `StickyHysteresisGate` on accuracy/coverage, `FSw/m`, null controls, and synthetic `A <-> B` switch latency |
| **CREATE** | `tests/test_group_a_and_b.py` | Local CPU unit tests verifying: (1) zero future leakage in `CompetitiveNullCalibratedHead` & `causal_event_features.py`, (2) exact antisymmetry $s_{\text{comp}}(B,A) = -s_{\text{comp}}(A,B)$, (3) strict `eeg.shape[1] == 6` modality separation, (4) `P0-01` fold isolation in Platt calibration, and (5) `BayesianAttentionStateFilter` artifact-hold, switch-latency, and `LLR_Gaze=0` fallback |

---

## 6. Compute Cost & Execution Sequence (Pending Approval)

| Step | Run Name | Scope | Kaggle `2x T4` Time | Purpose |
|---|---|---|---:|---|
| **Step 0 (Logit Export)** | `exp54_armC_logits_4subj` | 4 subj (`S15,S11,S16,S17`) | ~11 min | Re-runs frozen `EXP-54 Arm C` via `run_group_a_loso.py --mode baseline_armC` solely to export `logits_<sid>.npz` for paired Group B CPU evaluation (verifying identical metrics to `EXP-54 Arm C`) |
| **Step 1 (A1 Screen)** | `group_a1_comp_none_4subj` | 4 subj (`S15,S11,S16,S17`) | ~13 min | Tests `A1` competitive + null-calibrated tracking on frozen `17ch` audio & `6ch->9ch` EEG |
| **Step 2 (A2 Screen, if authorized)** | `group_a2_env9_4subj` & `group_a2_event20_4subj` | 4 subj (`S15,S11,S16,S17`) | ~26 min (2 × 13 min) | Compares `9ch` envelope-only vs `17ch` (from A1) vs `20ch` envelope+onsets+flux+modulation |
| **Step 3 (Group B CPU)** | `eval_group_b_inference.py` | Saved out-of-fold `logits_<sid>.npz` | **0 GPU min** (<2 min CPU) | Evaluates `BayesianAttentionStateFilter` (B1, B2) vs `StickyHysteresisGate` |
| **Step 4 (Final 18-Subj Confirmation)** | Winning config + `exp54_armC_none_18subj` | All 18 DTU subjects | ~50–100 min | Final publication-grade 18-subject paired LOSO table + Group B 18-subject evaluation |
