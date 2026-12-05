"""
EXP-54 Preparation & Validation Script: CAR Referencing Strategy Comparison (Dry-Run Only).

Prepares controlled comparison between:
  - 64ch_then_select (DTU standard: 64-ch CAR prior to channel slicing)
  - 6ch_car (6-ch CAR after channel slicing)
  (plus optional diagnostic arms: hemisphere_car, none)

Does NOT launch training.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.montage_config import DTU_SCALP_CHANNELS, TARGET_CHANNELS
from scripts.experiments.negative_controls import apply_trial_negative_control, apply_window_negative_control
from scripts.experiments.strict_loso_guard import validate_strict_loso_config
from src.preprocessing.experimental.car_config import VALID_CAR_MODES, apply_car_mode


def build_exp54_spec(checkpoint_path=None) -> dict:
    provenance = validate_strict_loso_config(checkpoint_path=checkpoint_path, base_seed=44, fold_idx=0)
    return {
        "experiment_id": "EXP-54",
        "title": "Six-Channel Common Average Reference (CAR) Ablation",
        "status": "PREPARED_DO_NOT_RUN_YET",
        "provenance": provenance,
        "montage": TARGET_CHANNELS,
        "split_protocol": "strict_18fold_loso (0 held-out subject calibration/tuning)",
        "fixed_controls": {
            "window_sec": 5.0,
            "hop_sec": 2.0,
            "batch_size": 512,
            "audio_features": "17ch_gammatone",
            "loss": "softplus_focal_margin_m0.35_t0.5",
            "sticky_gate": {"alpha": 0.85, "switch": 0.20, "maintain": 0.08, "n_confirm": 2},
            "negative_controls": ["zero_eeg", "shuffled_eeg_time", "swap_ab", "mismatched_trial", "label_perm"],
        },
        "arms": [
            {
                "name": "arm_a_64ch_then_select",
                "car_mode": "64ch_then_select",
                "cache_key": "dtu_6ch_64hz_64ch_then_select_dualband_v1",
            },
            {
                "name": "arm_b_6ch_car",
                "car_mode": "6ch_car",
                "cache_key": "dtu_6ch_64hz_6ch_car_dualband_v1",
            },
        ],
    }


def validate_exp54_pipeline() -> dict:
    spec = build_exp54_spec()
    scalp_names = [DTU_SCALP_CHANNELS[i] for i in range(64)]
    rng = np.random.default_rng(44)
    synth_64 = rng.standard_normal((128, 64)).astype(np.float32)
    outputs = {}
    for mode in VALID_CAR_MODES:
        out = apply_car_mode(synth_64, mode=mode, scalp_channel_names=scalp_names)
        assert out.shape == (128, 6) and np.isfinite(out).all()
        outputs[mode] = out
    assert not np.allclose(outputs["64ch_then_select"], outputs["6ch_car"])
    return spec


def main():
    parser = argparse.ArgumentParser(description="EXP-54 CAR Spec Validator (No Training)")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    spec = validate_exp54_pipeline()
    txt = json.dumps(spec, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
