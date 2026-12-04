"""Kaggle and local dataset/output path configuration for eeg_testing."""

from pathlib import Path

# Kaggle default mounts (read-only inputs)
DTU_EEG_ROOT = Path("/kaggle/input/datasets/lokeshgile/dtu-eeg-raw")
DTU_AUDIO_ROOT = Path("/kaggle/input/datasets/lokeshgile/eeg-audio")

# Kaggle writable output directory
OUTPUT_ROOT = Path("/kaggle/working/eeg_testing_outputs")

# Repository paths
REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIO_MAPPING_PATH = REPO_ROOT / "data" / "audio_mapping.json"

# Signal acquisition & processing defaults
DTU_RAW_FS_HZ = 512.0
TARGET_FS_HZ = 64.0
NOTCH_FREQ_HZ = 50.0
NOTCH_Q = 30.0
ANTI_ALIAS_CUTOFF_HZ = 24.0
HIGHPASS_RIDGE_HZ = 1.0
LOWPASS_RIDGE_HZ = 8.0
ERP_BAND_HZ = (1.0, 6.5)
ALPHA_BAND_HZ = (8.0, 13.0)
AUDIO_LOWPASS_HZ = 8.0
GAMMATONE_BANDS = 8
GAMMATONE_LOW_HZ = 100.0
GAMMATONE_HIGH_HZ = 7500.0
GAMMATONE_COMPRESSION = 0.6
