# `eeg_testing` — Six-Channel Wearable Auditory Attention Decoding (DTU Benchmark)

`eeg_testing` is an independent, Kaggle-first research repository for evaluating and developing **six-channel Auditory Attention Decoding (AAD)** models matched to our physical peri-auricular EEG hardware montage:

- **Left Hemisphere:** `FT7`, `T7`, `TP7`
- **Right Hemisphere:** `FT8`, `T8`, `TP8`
- **Fixed Channel Order:** `["FT7", "T7", "TP7", "FT8", "T8", "TP8"]`

> **Compute Rule:** All heavy preprocessing, LOSO evaluation, and GPU model training run exclusively on **Kaggle** using raw DTU datasets (`/kaggle/input/datasets/lokeshgile/dtu-eeg-raw` and `/kaggle/input/datasets/lokeshgile/eeg-audio`). Raw data, private recordings, checkpoints, and secrets are excluded from this repository.

---

## Repository Architecture

```text
eeg_testing/
├── configs/                 # Kaggle paths, TARGET_CHANNELS montage, Stage A & Stage B configs
├── data/audio_mapping.json  # Verified 18-subject x 60-trial DTU attended/unattended audio map
├── notebooks/               # Modular Kaggle notebooks (01 audit -> 02 smoke test -> 03 cmp -> 04 conformer)
├── src/
│   ├── data/                # Raw 512 Hz BioSemi .mat loader & audio mapping resolver
│   ├── preprocessing/       # Causal 50 Hz notch, CAR, EOG regression, 8:1 decimation, windowing
│   ├── audio/               # 8-band ERB Gammatone + broadband + causal onset extractor
│   ├── features/            # Future-lagged EEG design matrices for backward TRF / Ridge
│   ├── evaluation/          # Strict 18-fold LOSO Ridge baseline, ROC-AUC, paired tests
│   ├── models/              # Stage B SixChannelNeuroConformer (3-dipole DiffAttn Conformer)
│   └── training/            # Stage B subject-independent LOSO trainer
├── scripts/                 # CLI runners imported/invoked by Kaggle notebooks
└── docs/                    # Experiment protocol, Kaggle setup, and results interpretation
```

---

## Quick Start on Kaggle

### 1. Clone & Install
```bash
!git clone https://github.com/Loki3306/eeg_testing.git
%cd /kaggle/working/eeg_testing
!pip install -q -r requirements.txt
```

### 2. Stage A1 — Inspect Raw DTU EEG & Audio Datasets (CPU)
```bash
!python scripts/audit_dataset.py \
  --eeg-root /kaggle/input/datasets/lokeshgile/dtu-eeg-raw \
  --audio-root /kaggle/input/datasets/lokeshgile/eeg-audio \
  --output-root /kaggle/working/eeg_testing_outputs
```

### 3. Stage A2–A7 — Run Six-Channel LOSO Ridge Smoke Test (CPU)
```bash
!python scripts/run_smoke_test.py \
  --eeg-root /kaggle/input/datasets/lokeshgile/dtu-eeg-raw \
  --audio-root /kaggle/input/datasets/lokeshgile/eeg-audio \
  --output-root /kaggle/working/eeg_testing_outputs
```

### 4. Stage A6 — Compare 6-Channel vs. 8-Channel DTU Baselines (CPU)
```bash
!python scripts/evaluate_montages.py \
  --eeg-root /kaggle/input/datasets/lokeshgile/dtu-eeg-raw \
  --audio-root /kaggle/input/datasets/lokeshgile/eeg-audio \
  --output-root /kaggle/working/eeg_testing_outputs
```

### 5. Stage B — Six-Channel NeuroConformer (GPU, Gate-Protected)
*Run only after Stage A smoke-test results are reviewed and confirm 6-channel AAD signal.*
```bash
!python scripts/train_six_channel_conformer.py \
  --eeg-root /kaggle/input/datasets/lokeshgile/dtu-eeg-raw \
  --audio-root /kaggle/input/datasets/lokeshgile/eeg-audio \
  --output-root /kaggle/working/eeg_testing_outputs \
  --folds S1,S2 --epochs 12
```

---

## Experiment Status Checklist

| Item | Status | Notes |
| :--- | :--- | :--- |
| Independent `eeg_testing` repo & Kaggle configs | **Completed (Code)** | Ready on `main` |
| Raw 512 Hz DTU `.mat` loader & channel verifier | **Completed (Code)** | Verified against `S1.mat` schema |
| Stage A (`audit_dataset.py`, `run_smoke_test.py`, `evaluate_montages.py`) | **Ready — Not Yet Executed on Kaggle** | Awaits Kaggle CPU run |
| Stage B (`SixChannelNeuroConformer` + LOSO trainer) | **Implemented — Gate Locked** | Do not train until Stage A results reviewed |

---

## Known Limitations
- All raw datasets (`/kaggle/input/datasets/lokeshgile/...`) must be attached in Kaggle before running scripts.
- Stage B uses a dedicated 3-pair `Bilateral6ChDipoleBeamformer` (`FT7-FT8`, `T7-T8`, `TP7-TP8`) and does not reuse 8-channel weights trained on `near_ear_expanded` (`CP5/CP6/FC5/FC6` are absent in the 6-channel montage).
- No metrics are fabricated or assumed prior to Kaggle execution.
