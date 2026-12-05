"""
EXP-56 Preparation & Validation Script: Frequency-Aware EEG Branch Ablation (Dry-Run Only).

Compares strictly with fixed spatial configuration and training objective:
  - A: Existing shared SincConv ERP/Alpha reference (SixChannelNeuroConformerDecoder baseline)
  - B: Independent constrained ERP (1.0-6.5 Hz) + Alpha (8.0-13.0 Hz) branches
  - C: Independent constrained 4-band branches: Delta (1-4), Theta (4-8), Alpha (8-13), Beta (13-26 Hz)

Does NOT launch training.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.montage_config import TARGET_CHANNELS
from scripts.experiments.strict_loso_guard import validate_strict_loso_config
from src.models.experimental.six_channel_feature_encoder import SixChannelFeatureEncoder


def build_exp56_spec(checkpoint_path=None) -> dict:
    provenance = validate_strict_loso_config(checkpoint_path=checkpoint_path, base_seed=44, fold_idx=0)
    return {
        "experiment_id": "EXP-56",
        "title": "Independent Frequency-Aware Branch Ablation (2-Band vs 4-Band)",
        "status": "PREPARED_DO_NOT_RUN_YET",
        "provenance": provenance,
        "execution_priority_after_exp46": 2,
        "montage": TARGET_CHANNELS,
        "split_protocol": "strict_18fold_loso (0 held-out subject calibration/tuning)",
        "fixed_controls": {
            "spatial_mode": "winner of EXP-55 (validated on raw_plus_bilateral_9ch or raw_plus_all_differences_13ch)",
            "car_mode": "64ch_then_select",
            "audio_features": "17ch_gammatone",
            "loss": "softplus_focal_margin_m0.35_t0.5",
            "window_sec": 5.0,
            "hop_sec": 2.0,
            "batch_size": 512,
        },
        "arms": [
            {"name": "A_baseline_shared_sinc", "type": "existing_exp43_ref", "band_preset": "legacy_shared_sinc"},
            {"name": "B_independent_erp_alpha", "type": "FrequencyAwareEEGEncoder", "band_preset": "erp_alpha"},
            {"name": "C_independent_four_band", "type": "FrequencyAwareEEGEncoder", "band_preset": "four_band"},
        ],
    }


def validate_exp56_pipeline() -> dict:
    spec = build_exp56_spec()
    torch.manual_seed(44)
    x = torch.randn(2, 6, 320)
    for arm in spec["arms"]:
        if arm["band_preset"] == "legacy_shared_sinc":
            continue
        enc = SixChannelFeatureEncoder(
            spatial_mode="raw_plus_all_differences_13ch",
            band_preset=arm["band_preset"],
            fusion_strategy="learned_weights",
            out_dim=64,
            channel_names=TARGET_CHANNELS,
        )
        out, diag = enc(x, return_diagnostics=True)
        assert out.shape == (2, 64, 160)
        arm["bands"] = list(diag["branch_embeddings"].keys())
        arm["encoder_params"] = sum(p.numel() for p in enc.parameters())
    return spec


def main():
    parser = argparse.ArgumentParser(description="EXP-56 Frequency Spec Validator (No Training)")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    spec = validate_exp56_pipeline()
    txt = json.dumps(spec, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
