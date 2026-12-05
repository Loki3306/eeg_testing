"""
EXP-57 Preparation & Validation Script: Spatial-Frequency Fusion Ablation (Dry-Run Only).

Combines winning spatial representation (EXP-55) and winning band configuration (EXP-56),
comparing fusion strategies:
  - A: 'concat' (1x1 Conv linear projection across concatenated band embeddings)
  - B: 'learned_weights' (softmax scalar frequency weighting across bands)
  - C: 'band_attention' (cross-band multi-head attention pooling across band tokens)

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


def build_exp57_spec(checkpoint_path=None) -> dict:
    provenance = validate_strict_loso_config(checkpoint_path=checkpoint_path, base_seed=44, fold_idx=0)
    return {
        "experiment_id": "EXP-57",
        "title": "Spatial-Frequency Fusion Strategy Ablation",
        "status": "PREPARED_DO_NOT_RUN_YET",
        "provenance": provenance,
        "execution_priority_after_exp46": 3,
        "montage": TARGET_CHANNELS,
        "split_protocol": "strict_18fold_loso (0 held-out subject calibration/tuning)",
        "fixed_controls": {
            "spatial_mode": "winner_of_EXP55",
            "band_preset": "winner_of_EXP56",
            "car_mode": "64ch_then_select",
            "audio_features": "17ch_gammatone",
            "loss": "softplus_focal_margin_m0.35_t0.5",
        },
        "arms": [
            {"name": "A_concat_proj", "fusion_strategy": "concat"},
            {"name": "B_learned_scalar_weights", "fusion_strategy": "learned_weights"},
            {"name": "C_cross_band_attention", "fusion_strategy": "band_attention"},
        ],
    }


def validate_exp57_pipeline() -> dict:
    spec = build_exp57_spec()
    torch.manual_seed(44)
    x = torch.randn(2, 6, 320)
    for arm in spec["arms"]:
        enc = SixChannelFeatureEncoder(
            spatial_mode="raw_plus_all_differences_13ch",
            band_preset="four_band",
            fusion_strategy=arm["fusion_strategy"],
            out_dim=64,
            channel_names=TARGET_CHANNELS,
        )
        out, diag = enc(x, return_diagnostics=True)
        assert out.shape == (2, 64, 160) and torch.isfinite(out).all()
        arm["fusion_weights_init"] = diag["fusion_weights"]
        arm["encoder_params"] = sum(p.numel() for p in enc.parameters())
    return spec


def main():
    parser = argparse.ArgumentParser(description="EXP-57 Fusion Spec Validator (No Training)")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    spec = validate_exp57_pipeline()
    txt = json.dumps(spec, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
