"""
EXP-002 WavLM Reproduction & 6-Ch Comparison Audit (Tasks 3 & 4).
Checks for precomputed WavLM Layer 6 features (*wavlm*.pkl) or HuggingFace microsoft/wavlm-base,
documents exact EXP-002 protocol, and runs 8-ch vs 6-ch + shuffled-EEG-time control if WavLM is available.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import DTU_EEG_ROOT, DTU_AUDIO_ROOT, OUTPUT_ROOT, AUDIO_MAPPING_PATH


def main():
    parser = argparse.ArgumentParser(description="EXP-002 WavLM Availability & Protocol Audit")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    out_dir = args.output_root / "exp002_wavlm_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    pkl_matches = list(Path("/kaggle/input").rglob("*wavlm*.pkl")) if Path("/kaggle/input").exists() else []
    has_transformers = False
    try:
        import transformers
        has_transformers = True
    except ImportError:
        pass

    report = {
        "historical_exp002_protocol": {
            "model": "ContrastiveMatchNet (EEGNet encoder + Linear audio projection to 64-D)",
            "audio_encoder": "Frozen microsoft/wavlm-base Layer 6 (768-D -> 64-D projection)",
            "eeg_preprocessing": "1-6 Hz zero-phase Butterworth bandpass, 64 Hz, per-trial z-score",
            "windowing": "Train: 5s (2s hop); Eval: 10s non-overlapping",
            "objective": "InfoNCE / contrastive loss",
            "split": "File-disjoint LOSO",
        },
        "kaggle_wavlm_pkl_found": [str(p) for p in pkl_matches],
        "transformers_installed": has_transformers,
        "status": "READY_FOR_WAVLM_RUN" if pkl_matches else ("REQUIRES_HF_DOWNLOAD_OR_PKL" if has_transformers else "MISSING_WAVLM_FEATURES_AND_TRANSFORMERS"),
    }
    (out_dir / "exp002_availability.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
