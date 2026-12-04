# Experiment Protocol: Six-Channel Wearable AAD on DTU

## 1. Hardware Target Montage (`TARGET_CHANNELS`)
Exact physical montage matching our 6-channel hardware cap:
- **Left hemisphere:** `FT7`, `T7`, `TP7`
- **Right hemisphere:** `FT8`, `T8`, `TP8`
- **Canonical Channel Order:** `["FT7", "T7", "TP7", "FT8", "T8", "TP8"]`

## 2. Two-Stage Gated Workflow
1. **Stage A (CPU — Smoke Test & Montage Comparison):**
   - `scripts/audit_dataset.py`: Verifies all 18 raw DTU `S*.mat` files (512 Hz, 73 ch) and maps the 60 competing-talker intervals to `eeg-audio/*.wav` via `data/audio_mapping.json`.
   - `scripts/run_smoke_test.py`: Runs strict 18-fold LOSO Ridge Stimulus Reconstruction on `TARGET_CHANNELS` (causal 50 Hz notch $\to$ CAR $\to$ EOG regression $\to$ 8:1 decimation to 64 Hz $\to$ 1–8 Hz bandpass, future lags 0–250 ms, inner-CV regularization $\alpha$).
   - `scripts/evaluate_montages.py`: Compares `TARGET_CHANNELS` (6 ch) against `near_ear_expanded` (8 ch: `T7, T8, TP7, TP8, CP5, CP6, FC5, FC6`) and `near_ear_strict` (8 ch: `FT7, FT8, T7, T8, TP7, TP8, P7, P8`) on identical splits.
2. **Stage B (GPU — Only After Stage A Review):**
   - `scripts/train_six_channel_conformer.py`: Trains `SixChannelNeuroConformer` featuring a dedicated `Bilateral6ChDipoleBeamformer` (`FT7-FT8`, `T7-T8`, `TP7-TP8`) feeding the preserved DiffAttn Macaron Conformer and 17-ch Gammatone+Onset audio encoder.

## 3. Strict Anti-Leakage Rules
- All overlapping windows from a held-out test subject stay strictly outside training and inner validation.
- Hyperparameters ($\alpha$ in Ridge, checkpoint early stopping in Stage B) are selected strictly on an inner validation subject inside the training split.
- Audio mapping uses verified `data/audio_mapping.json` (`wavA` = attended, `wavB` = unattended).
