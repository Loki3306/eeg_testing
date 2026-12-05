"""
EXP-55 Preparation & Validation Script: Six-Channel Spatial Difference Ablation (Dry-Run Only).

Compares strictly with fixed frequency representation and training objective:
  - A: raw_6ch (6)
  - B: raw_plus_bilateral_9ch (6 + 3 bilateral dipoles)
  - C: raw_plus_all_differences_13ch (6 + 3 bilateral + 4 AP gradients)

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


def build_exp55_spec(checkpoint_path=None) -> dict:
    provenance = validate_strict_loso_config(checkpoint_path=checkpoint_path, base_seed=44, fold_idx=0)
    return {
        "experiment_id": "EXP-55",
        "title": "Six-Channel Spatial Difference Ablation",
        "status": "PREPARED_DO_NOT_RUN_YET",
        "provenance": provenance,
        "execution_priority_after_exp46": 1,
        "montage": TARGET_CHANNELS,
        "split_protocol": "strict_18fold_loso (0 held-out subject calibration/tuning)",
        "fixed_controls": {
            "car_mode": "64ch_then_select (consistent with EXP-43/46; 6ch_car tested separately in EXP-54)",
            "band_preset": "erp_alpha",
            "audio_features": "17ch_gammatone",
            "loss": "softplus_focal_margin_m0.35_t0.5",
            "window_sec": 5.0,
            "hop_sec": 2.0,
            "batch_size": 512,
        },
        "arms": [
            {"name": "A_raw_6ch", "spatial_mode": "raw_6ch", "in_spatial_ch": 6},
            {"name": "B_raw_plus_bilateral_9ch", "spatial_mode": "raw_plus_bilateral_9ch", "in_spatial_ch": 9},
            {"name": "C_raw_plus_all_13ch", "spatial_mode": "raw_plus_all_differences_13ch", "in_spatial_ch": 13},
        ],
    }


def validate_exp55_pipeline() -> dict:
    spec = build_exp55_spec()
    torch.manual_seed(44)
    x = torch.randn(2, 6, 320)
    for arm in spec["arms"]:
        enc = SixChannelFeatureEncoder(
            spatial_mode=arm["spatial_mode"],
            band_preset="erp_alpha",
            fusion_strategy="learned_weights",
            out_dim=64,
            channel_names=TARGET_CHANNELS,
        )
        out, diag = enc(x, return_diagnostics=True)
        assert out.shape == (2, 64, 160)
        assert diag["spatial_features"].shape == (2, arm["in_spatial_ch"], 320)
        arm["feature_names"] = diag["spatial_feature_names"]
        arm["encoder_params"] = sum(p.numel() for p in enc.parameters())
    return spec


def main():
    parser = argparse.ArgumentParser(description="EXP-55 Spatial Spec Validator (No Training)")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    spec = validate_exp55_pipeline()
    txt = json.dumps(spec, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
