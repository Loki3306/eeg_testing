# Gate 2 Conformer Code & Causality Audit

**Branch:** `exp/gate2-conformer-loto-lobo` (branched from `exp/gate1-generalization-diagnostic`; `best/6ch-aad-current-best` @ `ad4d896` untouched)  
**Target Architecture:** `CausalSixChannelNeuroConformer` (`340,092` parameters, **unmodified** from `scripts/experiments/run_phase2_causal_loso.py`)

---

## 1. Architecture & Hyperparameter Verification (`EXP-54 Arm C` Parity)

| Component | Exact Verified Definition | Parameters | Causality / Boundary Audit |
|---|---|---:|---|
| **EEG Input Contract** | `(B, 6, T)` (`FT7, T7, TP7, FT8, T8, TP8` @ `64 Hz`), sliced pre-preproc via `extract_strict_6ch_physical_uv` | — | `assert bx.shape[1] == 6` enforced; `58` non-target channels set to `NaN` produce bit-for-bit identical output. |
| **`SixChannelFeatureEncoder`** | `spatial_mode="raw_plus_bilateral_9ch"` (`6` raw + `3` L-R diffs), `band_preset="erp_alpha"` (`1.0-6.5 Hz`, `8.0-13.0 Hz`), `fusion_strategy="learned_weights"`, `stride=2` -> `32 Hz`, `d_model=64` | `23,186` | `BandConstrainedSincFilter` uses left-only `(64, 0)` padding; `conv1` uses `(2, 0)`; `dw` uses `(4, 0)`. **100% causal.** |
| **`CausalConformerBlock x 2` (EEG)** | `num_heads=4`, `ffn_dim=128`, `conv_kernel=31`, `use_diff_attn=True`, `dropout=0.25` | `129,408` | `CausalConformerConvModule` uses `(30, 0)` left-pad; `DifferentialMultiheadAttention` uses upper-triangular `-inf` mask (`diagonal=1`). **100% causal.** |
| **`CausalAudioEncoder`** | `17`-ch causal Gammatone (`gammatone_causal_17ch`) -> SE channel gating -> left-pad `(14, 0)` `Conv1d(k=15, stride=2)` -> `CausalConformerBlock x 2` | `146,409` | Convolutions and attention are left-only causal; SE `AdaptiveAvgPool1d(1)` pools strictly within the isolated 5s window `[s, s+320)`. |
| **`CausalPhysiologicalCrossAttention`** | `min_lag=0`, `max_lag=18` @ `64 Hz` -> `[0, 9]` @ `32 Hz` (`0 .. 281.25 ms`) | `33,600` | `lag = t_eeg - t_audio in [0, 9] >= 0`; EEG never queries future audio tokens. **100% causal.** |
| **`SiameseCrossModalScoringHead`** | Dual-path salience + unweighted lag correlation over `[0, 9]`, `head_dropout=0.35` | `7,489` | `salience_net` uses `Conv1d(k=3, padding=1)` intra-window (31.25 ms) within the isolated 5s window `[s, s+320)`. Zero cross-window leakage. Preserved unmodified per Gate 2 rules. |
| **Total & Training Objective** | `AdamW(lr=1.2e-4, wd=5e-2)`, `CosineAnnealingLR`, `epochs=12`, `patience=5`, `bs=512`, `hop=2.0s`, `seed=44`, `softplus` focal margin (`m=0.35, tau=0.50`) | **`340,092`** | Exact match to `EXP-54 Arm C`. |

---

## 2. Resolution of Gate 1 Swapped-Audio Observation

In Gate 1 Ridge and `EXP-54 Arm C`, `ctrl_swap_ab` was `~41%` while `T1` was `~59%` (instead of summing to `100%`).  
**Verified Root Cause:** `T1` evaluated `5s` windows at `0.5s` step (`~91` overlapping windows/trial), whereas `ctrl_swap_ab` evaluated `5s` windows at `5.0s` non-overlapping step (`~10` windows/trial).  
**Gate 2 Fix:** `run_gate2_conformer_within_subject.py` logs **both** `tier1_zero_shot_5s` (`0.5s` step) and `acc_5s_nonoverlap` (`5.0s` step), explicitly verifying `acc_5s_nonoverlap + ctrl_swap_ab == 100.0%` on every fold.

---

## 3. Pre-Existing LOSO Reference Check (Section 5)

- **`EXP-54 Arm A` (18 subj, `69.69%` Sticky):** Uses `64ch_then_select` (64-ch CAR) — **NOT** a valid 6-channel-only reference.
- **`EXP-54 Arm C` (4 subj `S15, S11, S16, S17`, `T1=59.36%`, `Sticky=68.46%`):** Valid 6-ch-only config, but **incomplete** (only 4/18 subjects). Full 18-subject Conformer LOSO (`~50 min` on `2x T4`) remains an additional benchmark if needed, not fabricated here.
