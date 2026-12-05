"""
Phase 2 Experimental Six-Channel Modules Test Suite (CPU-Only, Deterministic, Fixed Seeds).

Tests:
  - FrequencyAwareEEGEncoder (2-band ERP/Alpha & 4-band Delta/Theta/Alpha/Beta,
    synthetic sine preservation at [2, 5, 9, 11, 15, 20, 25] Hz, out-of-band attenuation, gradients)
  - SpatialDifference6Ch (raw_6ch, raw_plus_bilateral_9ch, raw_plus_all_differences_13ch,
    exact ordering/sign/missing/shape checks, gradients)
  - SixChannelFeatureEncoder (branch dims, fusion stability, determinism, diagnostics)
  - CARReferenceConfig & apply_car_mode (64ch_then_select, 6ch_car, hemisphere_car, none, NaN guard)
  - Production invariance & EXP54-57 preparation scripts
"""

from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.montage_config import DTU_SCALP_CHANNELS, TARGET_CHANNELS
from src.models.experimental.frequency_aware_eeg_encoder import FrequencyAwareEEGEncoder
from src.models.experimental.six_channel_feature_encoder import SixChannelFeatureEncoder
from src.models.experimental.spatial_difference_6ch import SpatialDifference6Ch
from src.models.neuro_conformer_6ch import SixChannelNeuroConformerDecoder
from src.preprocessing.experimental.car_config import VALID_CAR_MODES, apply_car_mode
from scripts.experiments.prepare_exp54_car import validate_exp54_pipeline
from scripts.experiments.prepare_exp55_spatial import validate_exp55_pipeline
from scripts.experiments.prepare_exp56_frequency import validate_exp56_pipeline
from scripts.experiments.prepare_exp57_fusion import validate_exp57_pipeline


# ─── Frequency Module Tests ───────────────────────────────────────────────────

def test_frequency_encoder_2band_sine_preservation_and_attenuation():
    torch.manual_seed(44)
    enc = FrequencyAwareEEGEncoder(in_channels=6, out_dim=64, band_preset="erp_alpha", sample_rate=64.0).eval()
    t = np.arange(512, dtype=np.float32) / 64.0

    # Verify strict cutoff isolation between ERP [1.0, 6.5] and Alpha [8.0, 13.0]
    f1_erp, f2_erp = enc.branches["erp"].filterbank.get_cutoffs_hz()
    f1_alp, f2_alp = enc.branches["alpha"].filterbank.get_cutoffs_hz()
    assert torch.all((f1_erp >= 1.0) & (f2_erp <= 6.5) & (f2_erp > f1_erp))
    assert torch.all((f1_alp >= 8.0) & (f2_alp <= 13.0) & (f2_alp > f1_alp))

    rms_table = {}
    for f_hz in [2, 5, 9, 11, 15, 20, 25]:
        x = torch.from_numpy(np.sin(2 * np.pi * f_hz * t)).view(1, 1, 512).repeat(1, 6, 1)
        with torch.no_grad():
            emb, diag = enc(x, return_diagnostics=True)
        assert emb.shape == (1, 64, 256)
        assert torch.isfinite(emb).all()
        erp_rms = float(torch.sqrt(torch.mean(diag["branch_filtered"]["erp"][:, :, 64:448] ** 2)))
        alp_rms = float(torch.sqrt(torch.mean(diag["branch_filtered"]["alpha"][:, :, 64:448] ** 2)))
        rms_table[f_hz] = (erp_rms, alp_rms)

    # ERP signals (2, 5 Hz) strongly preserved in ERP branch and attenuated in Alpha branch
    assert rms_table[2][0] > 0.30 and rms_table[2][1] < 0.05
    assert rms_table[5][0] > 0.30 and rms_table[5][1] < 0.05
    # Alpha signals (9, 11 Hz) strongly preserved in Alpha branch (no longer suppressed!) and attenuated in ERP branch
    assert rms_table[9][1] > 0.30 and rms_table[9][0] < 0.05
    assert rms_table[11][1] > 0.30 and rms_table[11][0] < 0.05
    # Stopband (20, 25 Hz) attenuated in both branches
    assert rms_table[20][0] < 0.05 and rms_table[20][1] < 0.05
    assert rms_table[25][0] < 0.05 and rms_table[25][1] < 0.05


def test_frequency_encoder_4band_sine_specificity_and_gradients():
    torch.manual_seed(44)
    enc = FrequencyAwareEEGEncoder(in_channels=6, out_dim=64, band_preset="four_band", sample_rate=64.0).eval()
    t = np.arange(512, dtype=np.float32) / 64.0

    # Check peak branch per representative center frequency [2, 6, 11, 20] Hz
    target_map = {2: "delta", 6: "theta", 11: "alpha", 20: "beta"}
    for f_hz, expected_top in target_map.items():
        x = torch.from_numpy(np.sin(2 * np.pi * f_hz * t)).view(1, 1, 512).repeat(1, 6, 1)
        with torch.no_grad():
            _, diag = enc(x, return_diagnostics=True)
        band_rms = {
            b: float(torch.sqrt(torch.mean(diag["branch_filtered"][b][:, :, 64:448] ** 2)))
            for b in ("delta", "theta", "alpha", "beta")
        }
        top_band = max(band_rms, key=band_rms.get)
        assert top_band == expected_top, f"At {f_hz} Hz expected {expected_top}, got {band_rms}"

    # Verify gradient flow and cutoff stability across all 4 branches
    enc.train()
    xr = torch.randn(3, 6, 320, requires_grad=True)
    out = enc(xr)
    (out ** 2).mean().backward()
    assert xr.grad is not None and torch.isfinite(xr.grad).all()
    for name in ("delta", "theta", "alpha", "beta"):
        fb = enc.branches[name].filterbank
        assert fb.f1_raw.grad is not None and fb.f1_raw.grad.norm().item() > 0
        assert fb.band_raw.grad is not None and fb.band_raw.grad.norm().item() > 0


# ─── Spatial Module Tests ─────────────────────────────────────────────────────

def test_spatial_difference_modes_values_and_validation():
    torch.manual_seed(44)
    # Known values: [FT7=10, T7=21, TP7=35, FT8=3, T8=14, TP8=29]
    x = torch.tensor([10.0, 21.0, 35.0, 3.0, 14.0, 29.0]).view(1, 6, 1).repeat(2, 1, 32).requires_grad_(True)

    s6 = SpatialDifference6Ch("raw_6ch", channel_names=TARGET_CHANNELS)
    y6 = s6(x)
    assert y6.shape == (2, 6, 32)
    assert torch.allclose(y6[0, :, 0], torch.tensor([10.0, 21.0, 35.0, 3.0, 14.0, 29.0]))

    s9 = SpatialDifference6Ch("raw_plus_bilateral_9ch", channel_names=TARGET_CHANNELS)
    y9 = s9(x)
    assert y9.shape == (2, 9, 32)
    assert torch.allclose(y9[0, :, 0], torch.tensor([10.0, 21.0, 35.0, 3.0, 14.0, 29.0, 7.0, 7.0, 6.0]))

    s13 = SpatialDifference6Ch("raw_plus_all_differences_13ch", channel_names=TARGET_CHANNELS)
    y13 = s13(x)
    assert y13.shape == (2, 13, 32)
    expected_13 = torch.tensor([10.0, 21.0, 35.0, 3.0, 14.0, 29.0, 7.0, 7.0, 6.0, -11.0, -14.0, -11.0, -15.0])
    assert torch.allclose(y13[0, :, 0], expected_13)
    assert len(s13.feature_names) == 13 and len(set(s13.feature_names)) == 13

    # Sign inversion symmetry check on differences
    y13_neg = s13(-x)
    assert torch.allclose(y13_neg, -y13)

    # Gradient check
    (y13 ** 2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and (x.grad.abs() > 0).all()

    # Error checks: wrong ordering, missing channel, bad shape
    with pytest.raises(ValueError):
        SpatialDifference6Ch("raw_6ch", channel_names=["T7", "FT7", "TP7", "FT8", "T8", "TP8"])
    with pytest.raises(ValueError):
        SpatialDifference6Ch("raw_6ch", channel_names=["FT7", "T7", "TP7", "FT8", "T8"])
    with pytest.raises(ValueError):
        s13(torch.randn(2, 8, 32))


# ─── Fusion Module Tests ──────────────────────────────────────────────────────

def test_six_channel_feature_encoder_fusion_and_determinism():
    for strategy in ("concat", "learned_weights", "band_attention"):
        torch.manual_seed(44)
        enc = SixChannelFeatureEncoder(
            spatial_mode="raw_plus_all_differences_13ch",
            band_preset="four_band",
            fusion_strategy=strategy,
            out_dim=64,
            channel_names=TARGET_CHANNELS,
        ).eval()
        x = torch.randn(3, 6, 320, requires_grad=True)
        with torch.no_grad():
            o1, d1 = enc(x, return_diagnostics=True)
            o2, _ = enc(x, return_diagnostics=True)
        assert o1.shape == (3, 64, 160)
        assert torch.isfinite(o1).all()
        assert torch.allclose(o1, o2, atol=1e-6)  # deterministic
        assert len(d1["branch_embeddings"]) == 4
        assert abs(sum(d1["fusion_weights"].values()) - 1.0) < 1e-4

        enc.train()
        out_tr = enc(x)
        (out_tr ** 2).mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

        # Also check 4D band-split input (B, 4, 6, 320)
        x4 = torch.randn(2, 4, 6, 320)
        out4 = enc(x4)
        assert out4.shape == (2, 64, 160)


# ─── CAR Adapter Tests ────────────────────────────────────────────────────────

def test_car_adapter_modes_and_validation():
    scalp_names = [DTU_SCALP_CHANNELS[i] for i in range(64)]
    data64 = np.arange(1, 65, dtype=np.float32)[None, :].repeat(50, axis=0)
    idx6 = [7, 14, 15, 42, 51, 52]

    out_dtu = apply_car_mode(data64, "64ch_then_select", scalp_names)
    assert out_dtu.shape == (50, 6)
    assert np.allclose(out_dtu[0], data64[0, idx6] - 32.5, atol=1e-5)

    out_6 = apply_car_mode(data64, "6ch_car", scalp_names)
    assert np.allclose(out_6.mean(axis=1), 0.0, atol=1e-5)
    assert not np.allclose(out_dtu, out_6)

    out_h = apply_car_mode(data64, "hemisphere_car", scalp_names)
    assert np.allclose(out_h[:, :3].mean(axis=1), 0.0, atol=1e-5)
    assert np.allclose(out_h[:, 3:].mean(axis=1), 0.0, atol=1e-5)

    out_n = apply_car_mode(data64, "none", scalp_names)
    assert np.allclose(out_n, data64[0, idx6], atol=1e-5)

    # Forbid 64ch_then_select on 6-ch input & reject NaNs
    with pytest.raises(ValueError):
        apply_car_mode(data64[:, idx6], "64ch_then_select", TARGET_CHANNELS)
    bad = data64.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        apply_car_mode(bad, "6ch_car", scalp_names)


# ─── Prep Scripts & Production Isolation Tests ────────────────────────────────

def test_experiment_prep_scripts_and_production_unchanged():
    assert validate_exp54_pipeline()["experiment_id"] == "EXP-54"
    assert validate_exp55_pipeline()["experiment_id"] == "EXP-55"
    assert validate_exp56_pipeline()["experiment_id"] == "EXP-56"
    assert validate_exp57_pipeline()["experiment_id"] == "EXP-57"

    # Verify production SixChannelNeuroConformerDecoder behavior intact & anti-symmetric
    torch.manual_seed(44)
    prod = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17).eval()
    e, a, b = torch.randn(2, 12, 320), torch.randn(2, 17, 320), torch.randn(2, 17, 320)
    d1, _, _ = prod(e, a, b)
    d2, _, _ = prod(e, b, a)
    assert torch.allclose(d1, -d2, atol=1e-5)
