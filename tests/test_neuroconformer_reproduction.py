"""
Unit tests for Phase 2 NeuroConformer-v4 + SpatialEEGAdapter + StickyHysteresisGate reproduction.
"""

import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.multiband_catcn import MultiBandCATCNDecoder
from src.models.spatial_adapter import SpatialEEGAdapter
from src.streaming.causal_filters import DualBandCausalEEGFilter
from src.selective_aad.temporal_gate import StickyHysteresisGate
from src.training.neuroconformer_pipeline import butter_lowpass_sosfilt, evaluate_windows, load_checkpoint_into_model


def test_model_param_count_and_antisymmetry():
    torch.manual_seed(44)
    m = MultiBandCATCNDecoder(
        eeg_channels=16,
        audio_bands=17,
        hidden_dim=64,
        min_lag_samples=-2,
        max_lag_samples=18,
        head_type="linear",
        dropout=0.25,
        head_dropout=0.35,
        use_sinc=True,
        arch="conformer",
        subsample_stride=2,
    ).eval()

    n_params = sum(p.numel() for p in m.parameters())
    assert n_params == 356220, f"Expected 356220 params, got {n_params}"
    assert len(m.state_dict()) == 179, f"Expected 179 state_dict tensors, got {len(m.state_dict())}"

    x = torch.randn(2, 16, 320)
    a = torch.randn(2, 17, 320)
    b = torch.randn(2, 17, 320)
    with torch.no_grad():
        d_ab, _, _ = m(x, a, b)
        d_ba, _, _ = m(x, b, a)
    assert torch.allclose(d_ab, -d_ba, atol=1e-6), "Siamese anti-symmetry violated!"


def test_local_checkpoint_strict_load_if_present():
    ckpt = Path("c:/Users/lokes/OneDrive/Documents/GitHub/ISEF_Project/checkpoints/hybrid_neuro_conformer_seed44.pt")
    if not ckpt.exists():
        return
    m = MultiBandCATCNDecoder(
        eeg_channels=16, audio_bands=17, hidden_dim=64, min_lag_samples=-2, max_lag_samples=18,
        head_type="linear", dropout=0.25, head_dropout=0.35, use_sinc=True, arch="conformer", subsample_stride=2,
    )
    miss, unexp = load_checkpoint_into_model(m, ckpt, torch.device("cpu"))
    assert miss == 0 and unexp == 0, f"Strict load mismatch: missing={miss}, unexpected={unexp}"


def test_dual_band_adapter_gate_and_controls():
    rng = np.random.default_rng(44)
    raw_eeg = rng.standard_normal((640, 8)).astype(np.float32)
    f = DualBandCausalEEGFilter(1.0, 6.5, 8.0, 13.0, fs=64.0, order=2, n_channels=8)
    erp, alpha = f.process_chunk(raw_eeg)
    eeg_16 = np.concatenate([erp, alpha], axis=-1)
    assert eeg_16.shape == (640, 16)

    ya_8 = butter_lowpass_sosfilt(np.abs(rng.standard_normal((8, 640)).astype(np.float32)), 8.0, 64.0)
    yb_8 = butter_lowpass_sosfilt(np.abs(rng.standard_normal((8, 640)).astype(np.float32)), 8.0, 64.0)
    ya_17 = np.concatenate([ya_8.mean(axis=0, keepdims=True), ya_8, np.maximum(0.0, np.diff(ya_8, prepend=ya_8[:, :1], axis=-1))], axis=0)
    yb_17 = np.concatenate([yb_8.mean(axis=0, keepdims=True), yb_8, np.maximum(0.0, np.diff(yb_8, prepend=yb_8[:, :1], axis=-1))], axis=0)

    adapter = SpatialEEGAdapter(channels=16)
    assert adapter.identity_regularization_loss().item() == 0.0

    m = MultiBandCATCNDecoder(
        eeg_channels=16, audio_bands=17, hidden_dim=64, min_lag_samples=-2, max_lag_samples=18,
        head_type="linear", dropout=0.25, head_dropout=0.35, use_sinc=True, arch="conformer", subsample_stride=2,
    ).eval()
    dev = torch.device("cpu")
    acc_true, n_w = evaluate_windows(m, [eeg_16], [ya_17], [yb_17], 320, dev, adapter=adapter, control_mode="true")
    acc_swap, _ = evaluate_windows(m, [eeg_16], [ya_17], [yb_17], 320, dev, adapter=adapter, control_mode="swap_ab")
    assert n_w == 2
    assert abs((acc_true + acc_swap) - 100.0) < 1e-4, f"Expected true + swap == 100%, got {acc_true} + {acc_swap}"

    gate = StickyHysteresisGate(alpha=0.85, threshold_switch=0.20, threshold_maintain=0.08, n_confirm=2)
    out1 = gate.update(0.5, is_artifact=False)
    out2 = gate.update(0.5, is_artifact=False)
    assert out1["decision"] in ("A", "B", "HOLD", "NEUTRAL", "NEUTRAL_HOLD")
    assert out2["decision"] == "A"


if __name__ == "__main__":
    test_model_param_count_and_antisymmetry()
    test_local_checkpoint_strict_load_if_present()
    test_dual_band_adapter_gate_and_controls()
    print("ALL_NEUROCONFORMER_REPRODUCTION_TESTS_PASSED")
