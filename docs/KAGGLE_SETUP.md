# Kaggle Setup & Execution Guide

## 1. Attach Datasets in Kaggle Notebook
Ensure your Kaggle notebook attaches both datasets (mounted read-only):
- `/kaggle/input/datasets/lokeshgile/dtu-eeg-raw` (18 raw `.mat` files: `S1.mat`..`S18.mat`)
- `/kaggle/input/datasets/lokeshgile/eeg-audio` (DTU speech `.wav` files)

## 2. Clone & Update Commands (Using Actual GitHub Username `Loki3306`)

### Initial Clone
```bash
!git clone https://github.com/Loki3306/eeg_testing.git
%cd /kaggle/working/eeg_testing
!pip install -q -r requirements.txt
```

### Pull Future Updates
```bash
%cd /kaggle/working/eeg_testing
!git pull origin main
```

## 3. Stage A Commands (Run on Kaggle CPU First)
```bash
# 1. Verify dataset access & generate inventory
!python scripts/audit_dataset.py \
  --eeg-root /kaggle/input/datasets/lokeshgile/dtu-eeg-raw \
  --audio-root /kaggle/input/datasets/lokeshgile/eeg-audio \
  --output-root /kaggle/working/eeg_testing_outputs

# 2. Run 6-channel LOSO Ridge smoke test
!python scripts/run_smoke_test.py \
  --eeg-root /kaggle/input/datasets/lokeshgile/dtu-eeg-raw \
  --audio-root /kaggle/input/datasets/lokeshgile/eeg-audio \
  --output-root /kaggle/working/eeg_testing_outputs

# 3. Compare 6-ch vs 8-ch montages on identical LOSO folds
!python scripts/evaluate_montages.py \
  --eeg-root /kaggle/input/datasets/lokeshgile/dtu-eeg-raw \
  --audio-root /kaggle/input/datasets/lokeshgile/eeg-audio \
  --output-root /kaggle/working/eeg_testing_outputs
```
*(Tip: pass `--max-subjects 4` for a rapid 2-minute sanity check before running all 18 subjects.)*

## 4. Stage B Command (Run on Kaggle GPU Only After Reviewing Stage A)
```bash
!python scripts/train_six_channel_conformer.py \
  --eeg-root /kaggle/input/datasets/lokeshgile/dtu-eeg-raw \
  --audio-root /kaggle/input/datasets/lokeshgile/eeg-audio \
  --output-root /kaggle/working/eeg_testing_outputs \
  --folds S1,S2 --epochs 12
```
