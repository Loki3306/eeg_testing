# Final Implementation Specification & File-Change Plan: Group A1, Group A2, and Group B (Corrected v2)

**Parent Frozen Baseline:** `best/6ch-aad-current-best` (`ad4d896`, code tag `v2.0-6ch-aad-frozen-code` at `bc9f9ac`)  
**Active Experimental Branch:** `exp/group-a1-competitive-tracking`  
**Status:** Corrected Specification + CPU Implementation + Unit Tests (**NO GPU jobs launched**)

---

## 0. Baseline Reference & Enforced Six-Physical-Channel Contract

### 0.1 Valid Six-Channel Reference vs. Historical 64-Channel CAR Run
- **`EXP-54 Arm A` (`64ch_then_select`, 18 subjects, `Sticky = 69.69%`) is NOT a valid six-channel-only reference**, because it computes Common Average Reference across all 64 scalp channels prior to slicing the 6 around-ear channels.
- **`EXP-54 Arm C` (`car_mode="none"`, `raw_plus_bilateral_9ch`, `erp_alpha`, `learned_weights`) is the provisional paired six-channel-only reference.** Its existing result (`T1 = 59.36%`, `Sticky = 68.46%`, `Cov = 56.96%`, `FSw = 1.00/min`) covers **only the 4 screening subjects (`S15, S11, S16, S17`)**. Full 18-subject confirmation of both `Arm C` and any winning candidate remains mandatory in Stage 5.

### 0.2 Enforced Six-Physical-Channel Data Contract
1. **Pre-Preprocessing Selection:** Raw 512 Hz EEG is sliced to the exact 6 physical channels `TARGET_CHANNELS = ["FT7", "T7", "TP7", "FT8", "T8", "TP8"]` (`shape = (T, 6)`) *before* entering filtering, decimation, baseline removal, or normalization (`extract_strict_6ch_raw`).
2. **No 64-Channel Operations:** `StrictSixChannelPreprocessor` rejects any input with `shape[1] != 6` and explicitly forbids `car_mode == "64ch_then_select"`. Non-target electrodes are never read or consumed.
3. **External Model Contract:** `enforce_6ch_eeg_tensor(eeg)` enforces `eeg.ndim == 3 and eeg.shape[1] == 6` (`(B, 6, T)`) at the entry of `SixChannelCompetitiveDecoder.encode_eeg()` and `forward()`.
4. **Internal Spatial Derivation Only:** The 9-channel spatial representation (`raw_plus_bilateral_9ch`: 6 raw + `FT7-FT8`, `T7-T8`, `TP7-TP8`) is computed deterministically *inside* `SixChannelFeatureEncoder` solely from those 6 input channels.
5. **Modality Separation:** Acoustic features (`9ch`, `17ch`, or `20ch`) enter **only** `CausalAudioEncoder` (`audio_a`, `audio_b`) and never enter the EEG pathway.

---

## 1. Sub-Experiment A1: Competitive & Null-Calibrated Neural Tracking

### 1.1 Isolation Against `EXP-54 Arm C`
- **EEG Pathway:** Unchanged (`(B, 6, T)` -> `SixChannelFeatureEncoder(raw_plus_bilateral_9ch, erp_alpha, learned_weights)` -> `CausalConformerBlock x 2` -> $Z_E \in \mathbb{R}^{B \times 64 \times T'}$ at $32\text{ Hz}$).
- **Audio Pathway:** Unchanged (`(B, 17, T)` from `gammatone_causal_17ch` -> `CausalAudioEncoder` -> $Z_A, Z_B, Z_N \in \mathbb{R}^{B \times 64 \times T'}$).
- **Single Architectural Change:** Replace independent `SiameseCrossModalScoringHead` with strictly causal `CompetitiveNullCalibratedHead` (`src/models/experimental/competitive_scoring_head.py`).

### 1.2 Exact Equations of `CompetitiveNullCalibratedHead`
All operations inside `CompetitiveNullCalibratedHead` run in `float32` (autocast disabled) for numerical stability on zero-energy inputs and have **zero future-sample dependence** at every frame $t \in \{0, \dots, T'-1\}$:

1. **Shift-Invariant Causal Prefix Normalization ($\hat{U}$):**
   For any latent sequence $U \in \mathbb{R}^{B \times D \times T'}$, define $d_{b,c,k} = U_{b,c,k} - U_{b,c,0}$. At each step $t \in \{0, \dots, T'-1\}$:
   $$\mu_d(b,c,t) = \frac{1}{t+1}\sum_{k=0}^{t} d_{b,c,k}, \qquad v_U(b,c,t) = \max\!\left(0,\; \frac{1}{t+1}\sum_{k=0}^{t} d_{b,c,k}^2 - \mu_d(b,c,t)^2\right)$$
   $$\mu_U(b,c,t) = U_{b,c,0} + \mu_d(b,c,t), \qquad \hat{U}_{b,c,t} = \frac{U_{b,c,t} - \mu_U(b,c,t)}{\sqrt{v_U(b,c,t) + \epsilon_{\text{std}}}}, \quad \epsilon_{\text{std}} = 10^{-6}$$
   *Properties:* Depends strictly on frames $0 \dots t$; for zero-energy or constant inputs ($U_{b,c,k} \equiv \text{const}$), $d_{b,c,k} \equiv 0 \implies \hat{U}_{b,c,t} \equiv 0$ with zero `NaN`/`Inf`.

2. **Normalized Projection Coefficient ($c_{u,v}$) & Co-Modulation Residualization:**
   Evaluated over prefix $0 \dots t$ (with $t = T'-1$ for window decision):
   $$c_{u,v}(b, d; t) = \frac{\sum_{k=0}^{t} \hat{Z}_u(b, d, k)\,\hat{Z}_v(b, d, k)}{\sum_{k=0}^{t} \hat{Z}_v(b, d, k)^2 + \epsilon_{\text{proj}}}, \qquad \epsilon_{\text{proj}} = 10^{-6}$$
   $$\tilde{Z}_{u \perp v}(b, d, k) = \hat{Z}_u(b, d, k) - \sigma(\eta)\,c_{u,v}(b, d; t)\,\hat{Z}_v(b, d, k), \qquad k \in \{0, \dots, t\}$$
   where $\eta \in \mathbb{R}$ is a learnable scalar initialized at $\eta_0 = -2.1972246$ ($\sigma(\eta_0) = 0.10$). Notice $c_{u,v}$ is an exact least-squares projection coefficient onto $\hat{Z}_v$ regardless of the norm of $\hat{Z}_v$, and cleanly evaluates to $0$ when $\hat{Z}_v \equiv 0$.

3. **Strictly Causal Multi-Lag Alignment Vector $\phi_t(Z_{E \leftarrow k}, V) \in \mathbb{R}^{B \times 2 D L}$ ($L=10$, $\tau \in \{0, \dots, 9\}$):**
   - Salience logits: $g_k = \text{SalienceConv}_{\text{causal}}(\hat{Z}_k) \in \mathbb{R}^{B \times 1 \times T'}$ using left-only causal padding `(2, 0)` on `Conv1d(D, 32, kernel_size=3, padding=0)`.
   - Prefix softmax weights over $\{0, \dots, t\}$: $w_k(0:t) = \text{softmax}(g_k(0:t))$.
   - For each physiological lag $\tau \in \{0, \dots, 9\}$ ($0$ to $281.25\text{ ms}$ causal cortical lag; if $t < \tau$, correlation for lag $\tau$ is $0$):
     $$r_{\tau}^{\text{sal}}(b, d) = \sum_{m=\tau}^{t} \hat{Z}_{E \leftarrow k}(b, d, m)\,V(b, d, m - \tau)\,\tilde{w}_k(b, m - \tau), \quad \tilde{w}_k(b, m-\tau) = \frac{w_k(b, m-\tau)}{\sum_{j=\tau}^{t} w_k(b, j) + 10^{-8}}$$
     $$r_{\tau}^{\text{unw}}(b, d) = \frac{1}{t - \tau + 1}\sum_{m=\tau}^{t} \hat{Z}_{E \leftarrow k}(b, d, m)\,V(b, d, m - \tau)$$
   - $\phi_t(Z_{E \leftarrow k}, V) = \text{concat}\big([r_0^{\text{sal}}, \dots, r_9^{\text{sal}}, r_0^{\text{unw}}, \dots, r_9^{\text{unw}}]\big) \in \mathbb{R}^{B \times 1280}$, followed by `Dropout(p=0.35)` during training.

4. **Candidate Scores, Antisymmetric Competitive Score, and Coupling Reliability:**
   With bias-free linear heads $w_{\text{couple}}, w_{\text{comp}} \in \mathbb{R}^{1280}$ (`bias=False`):
   $$s_k(t) = w_{\text{couple}}^\top \phi_t(Z_{E \leftarrow k}, \hat{Z}_k), \qquad k \in \{A, B, N\}$$
   $$s_{\text{comp}}(A, B; t) = \big(s_A(t) - s_B(t)\big) + w_{\text{comp}}^\top \Big(\phi_t(Z_{E \leftarrow A}, \tilde{Z}_{A \perp B}) - \phi_t(Z_{E \leftarrow B}, \tilde{Z}_{B \perp A})\Big)$$
   $$q_{\text{couple}}(A, B, N; t) = \max\big(s_A(t), s_B(t)\big) - s_N(t)$$
   - **Exact Antisymmetry:** $s_{\text{comp}}(B, A; t) = -s_{\text{comp}}(A, B; t)$ identically for all inputs and all $t$.

### 1.3 Exact Mathematical Loss Objective (`L_comp`, `L_null`, `L_ign`)
For batch size $B$, candidate streams $(C_{1,i}, C_{2,i})$ with random 50/50 slot assignment $y_i \in \{+1, -1\}$ ($y_i = +1 \implies C_{1,i}$ attended, $C_{2,i}$ ignored; $y_i = -1 \implies C_{2,i}$ attended, $C_{1,i}$ ignored), evaluated at window end $t = T'-1$:
- Oriented competitive margin: $\Delta_i = y_i \cdot s_{\text{comp}}(C_{1,i}, C_{2,i})$
- Attended coupling score: $s_{\text{att}, i} = s_{C_1, i}$ if $y_i = +1$ else $s_{C_2, i}$
- Ignored coupling score: $s_{\text{ign}, i} = s_{C_2, i}$ if $y_i = +1$ else $s_{C_1, i}$
- Null coupling score: $s_{\text{null}, i} = s_{N, i}$, where null audio $A_{N,i}$ is drawn 50/50 per sample from **(a) same-trial circularly shifted audio** (shifted by $\ge 10\text{ s}$ = $640$ samples at $64\text{ Hz}$, preserving speaker identity while breaking EEG alignment) and **(b) mismatched-trial audio** (deranged trial index in the batch/bank).

With margins $m_{\text{comp}} = 0.35$, $m_{\text{null}} = 0.35$, temperature $\tau = 0.50$, deadzone $\epsilon_{\text{ign}} = 0.25$, and weights $\lambda_{\text{null}} = 0.30$, $\lambda_{\text{ign}} = 0.10$:

$$\mathcal{L}_{\text{comp}} = \frac{1}{B}\sum_{i=1}^{B} w_{f,i}\,\tau\,\text{softplus}\!\left(\frac{m_{\text{comp}} - \Delta_i}{\tau}\right), \qquad w_{f,i} = \text{clip}\!\Big(1 - \sigma\!\left(\frac{\Delta_i}{\tau}\right),\; 0.15,\; 1.0\Big)$$
$$\mathcal{L}_{\text{null}} = \frac{1}{B}\sum_{i=1}^{B} \tau\,\text{softplus}\!\left(\frac{m_{\text{null}} - (s_{\text{att}, i} - s_{\text{null}, i})}{\tau}\right)$$
$$\mathcal{L}_{\text{ign}} = \frac{1}{B}\sum_{i=1}^{B} \max\!\Big(0,\; \big|s_{\text{ign}, i} - s_{\text{null}, i}\big| - \epsilon_{\text{ign}}\Big)^2$$
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{comp}} + \lambda_{\text{null}}\,\mathcal{L}_{\text{null}} + \lambda_{\text{ign}}\,\mathcal{L}_{\text{ign}}$$
where $\text{softplus}(z) = \log(1 + e^z)$ via `F.softplus`.

---

## 2. Sub-Experiment A2: Exact 20-Channel Causal Audio Feature Specification

All A2 audio extraction lives in `src/audio/causal_event_features.py` (`target_fs = 64 Hz`, `dtype = float32`), strictly separate from EEG.

### 2.1 Causal Extraction & Boundary Handling (Zero Future Samples)
Given mono waveform $x[n]$ (`float64`) at native rate $f_s$:
1. **8 ERB Center Frequencies:** $f_0 < \dots < f_7$ via `_erb_space(100.0, min(7500.0, fs/2 - 1.0), 8)` (e.g., `[100.0, 290.2, 571.6, 987.9, 1603.7, 2514.6, 3862.1, 5855.3] Hz` for $f_s \ge 16\text{ kHz}$).
2. **Per-Band Causal Envelope ($b \in \{0, \dots, 7\}$):**
   - Causal FIR Gammatone filter `signal.gammatone(f_b, "fir", fs=fs)` applied via one-sided `signal.lfilter(b_gt, a_gt, x)` (zero lookahead).
   - Power-law compression: $c_b[n] = |u_b[n]|^{0.6}$.
   - Causal 3rd-order `8.0 Hz` Butterworth low-pass at $f_s$ via `signal.sosfilt` (`zi = sosfilt_zi * c_b[0]`).
   - **Causal Past-Sample Decimation to `64 Hz`:** Sample at exact arrived indices $n_k = \lfloor k \cdot f_s / 64 \rfloor$ for $k = 0, \dots, \lfloor (N - 1) \cdot 64 / f_s \rfloor$ (accesses strictly $n \le k \cdot f_s / 64$, zero symmetric polyphase lookahead), followed by causal 2nd-order `8.0 Hz` Butterworth `sosfilt` at `64 Hz` (`zi = sosfilt_zi * env_b[0]`), yielding $y_b[t]$ at `64 Hz`.
3. **Exact Channel Ordering (`0..19` at `64 Hz`):**

| Ch Index | Name | Mathematical Definition (at `64 Hz` step $t$, with $y[-1] := y[0]$) | Mode Inclusion |
|---:|---|---|---|
| `0` | `bb_env` | $\bar{y}[t] = \frac{1}{8}\sum_{b=0}^{7} y_b[t]$ | `env9`, `ref17`, `event20` |
| `1..8` | `erb_env_0..7` | $y_0[t], \dots, y_7[t]$ (ERB bands low $\to$ high) | `env9`, `ref17`, `event20` |
| `9..16` | `erb_onset_0..7` | $o_b[t] = \max(0,\, y_b[t] - y_b[t-1])$ for $b = 0 \dots 7$ | `ref17`, `event20` |
| `17` | `spectral_flux_l2` | $F_{\text{L2}}[t] = \sqrt{\sum_{b=0}^{7} o_b[t]^2 + 10^{-12}} - 10^{-6}$ | `event20` |
| `18` | `bb_onset` | $o_{\text{bb}}[t] = \max(0,\, \bar{y}[t] - \bar{y}[t-1])$ | `event20` |
| `19` | `syllabic_mod_2_8hz` | Causal 2nd-order `2.0–8.0 Hz` Butterworth bandpass `sosfilt` on $\bar{y}[t]$ (`zi = sosfilt_zi * bar_y[0]`) | `event20` |

4. **Per-Stimulus Causal Normalization (No Cross-Trial Leakage, No Full-Trial Z-Score):**
   - A fresh `CausalRunningNormalizer(n_channels=C_aud, eps=1e-6)` is `reset()` at the start of every audio stimulus file and stepped causally along time (`step_chunk`), so frame $t$ uses only statistics from frames $0 \dots t$ of that single audio file.
   - Note: `baseline_armC` and `a1_competitive` retain the exact `extract_causal_gammatone_17ch` cache from `EXP-54 Arm C` so Stage 0 and Stage 2 are 100% paired with historical `EXP-54 Arm C`; Stage 3 (`A2`) compares `a2_env9` vs `a2_ref17` vs `a2_event20` under the identical strictly causal decimation pipeline.

---

## 3. Group B: Strictly EEG-Only Sequential Bayesian Inference

**Zero Gaze Scope:** Group B contains **no** gaze variables, parameters, interfaces, or placeholders. It consumes strictly the EEG-derived out-of-fold predictions saved in `logits_<sid>.npz`:

$$\text{LLR}_{\text{Combined}}(t) = \text{LLR}_{\text{EEG}}(t)$$

- **Artifact Handling:** When `sq_valid[t] == False` (`SignalQualityMonitor`), $\text{LLR}_{\text{EEG}}(t) = 0$ (prior log-odds held without corruption).
- **Leak-Free Calibration (`P0-01`):** Logistic scaling weights $(\beta_1, \beta_\alpha)$ mapping $(\Delta(t), \text{alpha\_lat}(t)) \mapsto \text{LLR}_{\text{EEG}}(t)$ are fitted **exclusively** on `val_delta` / `val_alpha_lat` / `val_labels` from the 17 training subjects of each LOSO fold, never touching the held-out subject.
- **2-State Markov Log-Odds Filter:**
  $$L_t^{-} = \log\!\frac{(1 - p_{\text{switch}}) e^{L_{t-1}^{+}} + p_{\text{switch}}}{p_{\text{switch}} e^{L_{t-1}^{+}} + (1 - p_{\text{switch}})}, \qquad L_t^{+} = L_t^{-} + \text{LLR}_{\text{EEG}}(t), \qquad P_t(A) = \sigma(L_t^{+})$$
- **Abstention Policy:** Confidence $c_t = \max(P_t(A), 1 - P_t(A))$; emit `ABSTAIN` if $c_t < \tau_{\text{abstain}}$ (or optional null-coupling gate $q_{\text{couple}}(t) < \tau_{\text{null}}$).

---

## 4. Predeclared Statistically Disciplined Screening & Acceptance Protocol

1. **Paired 4-Subject Screening Set:** `S15, S11, S16, S17` (`seed=44`, identical fold indices, trial splits, preprocessing, and window grids as `baseline_armC`).
2. **Primary Screening Endpoint:** **`tier1_zero_shot_5s` (`T1`)**.
   - Must achieve **`>= +1.50 pp` paired mean gain** over `baseline_armC` **AND** **`> 0.0 pp` gain on at least 3 of 4 subjects**.
   - *Secondary metrics* (`sticky_5s`, `sticky_cov`, `sticky_fsw`, `acc_10s`, `acc_20s`) are reported in full but **cannot** rescue a failed `T1` primary endpoint.
3. **Mandatory Safety & Null Constraints:**
   - `sticky_cov >= 55.0%` and `sticky_fsw <= 1.15 / min`.
   - `ctrl_zero_eeg`, `ctrl_shuf_eeg`, `ctrl_mismatched_trial`, and `ctrl_time_shift_10s` all within **`47.0%–53.0%`**; `ctrl_swap_ab <= 44.0%`.
4. **18-Subject Confirmation Gate:** Passing the 4-subject screen **only authorizes Stage 5** (full 18-subject LOSO paired against 18-subject `baseline_armC`).

---

## 5. Exact Isolated File List (Zero Modifications to Frozen Files)

- `src/models/experimental/competitive_scoring_head.py` *(new)*
- `src/audio/causal_event_features.py` *(new)*
- `scripts/experiments/negative_controls_extended.py` *(new)*
- `scripts/experiments/run_group_a_loso.py` *(new)*
- `src/selective_aad/bayesian_state_filter.py` *(new)*
- `scripts/experiments/eval_group_b_inference.py` *(new)*
- `tests/test_group_a_and_b.py` *(new)*
