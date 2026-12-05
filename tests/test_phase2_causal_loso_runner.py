"""CPU verification tests for run_phase2_causal_loso.py (causality, shapes, anti-symmetry, P0-01 guard)."""
from pathlib import Path
import sys
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments.run_phase2_causal_loso import CausalSixChannelNeuroConformer
from scripts.experiments.strict_loso_guard import validate_strict_loso_config


def test_causal_decoder_shapes_causality_and_antisymmetry():
    torch.manual_seed(44)
    for preset in ("erp_alpha", "four_band"):
        for strat in ("concat", "learned_weights", "band_attention"):
            m = CausalSixChannelNeuroConformer(
                spatial_mode="raw_plus_all_differences_13ch",
                band_preset=preset,
                fusion_strategy=strat,
            ).eval()
            e = torch.randn(2, 6, 320)
            a = torch.randn(2, 17, 320)
            b = torch.randn(2, 17, 320)
            with torch.no_grad():
                d1, (la, lb), (ze, za, zb) = m(e, a, b)
                d2, _, _ = m(e, b, a)
            assert d1.shape == (2,) and ze.shape == za.shape == zb.shape == (2, 64, 160)
            assert torch.allclose(d1, -d2, atol=1e-5)

            # Future perturbation at t >= 150 must not alter encode_eeg[:, :, :75]
            e_fut = e.clone()
            e_fut[:, :, 150:] += 500.0
            with torch.no_grad():
                assert torch.allclose(m.encode_eeg(e)[:, :, :75], m.encode_eeg(e_fut)[:, :, :75], atol=1e-6)


def test_causal_decoder_rejects_negative_cross_lag_and_seed44():
    with pytest.raises(ValueError, match="min_lag >= 0"):
        CausalSixChannelNeuroConformer(min_lag=-2)
    with pytest.raises(ValueError, match="P0-01"):
        validate_strict_loso_config("checkpoints/hybrid_neuro_conformer_seed44.pt", held_out_subject="S1")
