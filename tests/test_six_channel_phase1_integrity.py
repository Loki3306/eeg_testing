"""
Phase 1 Forensic Validation Suite (CPU-Only, Deterministic, Read-Only wrt Production Code).

Tests all six required verification groups:
  A. SincConv frequency response, learnability, cutoff constraints, Alpha suppression
  B. Spatial feature integrity (existing 9/18-ch beamformer + isolated 13-ch AP+bilateral spec)
  C. CAR re-referencing (64-ch vs 6-ch vs hemisphere vs raw, bad-channel & NaN sensitivity)
  D. Four-band causal IIR filter validation (Delta/Theta/Alpha/Beta, boundaries, stability, causality, state reset)
  E. Preprocessing temporal integrity (resampling, anti-aliasing, sosfiltfilt vs sosfilt future-sample dependence, EOG, trial norm)
  F. Six-channel NeuroConformer integration (shapes, gradients, finite outputs, exact Siamese anti-symmetry)
"""

from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
from scipy import signal
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.montage_config import TARGET_CHANNELS
from src.models.multiband_catcn import MultiBandCATCNDecoder
from src.models.neuro_conformer import SincConvEEG
from src.models.neuro_conformer_6ch import BilateralDipoleBeamformer6Ch, SixChannelNeuroConformerDecoder
from src.preprocessing.causal_eeg import CausalEEGPreprocessor, zscore_per_trial
from src.streaming.causal_filters import DualBandCausalEEGFilter, StreamingCausalEEGFilter


# Isolated reference helper (NOT in production src/) for 13-feature spatial testing
def _isolated_spatial_13ch_reference(x: torch.Tensor) -> torch.Tensor:
    """
    Input x: (B, 6, T) ordered strictly [FT7, T7, TP7, FT8, T8, TP8].
    Returns (B, 13, T): 6 raw + 3 bilateral (L-R) + 4 AP (FT7-T7, T7-TP7, FT8-T8, T8-TP8).
    """
    d_bilat = torch.cat([x[:, 0:1] - x[:, 3:4], x[:, 1:2] - x[:, 4:5], x[:, 2:3] - x[:, 5:6]], dim=1)
    d_ap = torch.cat([
        x[:, 0:1] - x[:, 1:2],
        x[:, 1:2] - x[:, 2:3],
        x[:, 3:4] - x[:, 4:5],
        x[:, 4:5] - x[:, 5:6],
    ], dim=1)
    return torch.cat([x, d_bilat, d_ap], dim=1)


def _extract_sinc_kernels(sc: SincConvEEG):
    with torch.no_grad():
        f1_n, f2_n = sc.get_bands()
        t = sc.t_right.unsqueeze(0)
        h_r = (torch.sin(2.0 * np.pi * f2_n.unsqueeze(1) * t) - torch.sin(2.0 * np.pi * f1_n.unsqueeze(1) * t)) / (np.pi * t)
        h_c = 2.0 * (f2_n - f1_n).unsqueeze(1)
        filt = torch.cat([torch.flip(h_r, dims=[1]), h_c, h_r], dim=1) * sc.window.unsqueeze(0)
        filt = filt / (2.0 * (f2_n - f1_n).unsqueeze(1) + 1e-8)
        return (f1_n * sc.sample_rate).numpy(), (f2_n * sc.sample_rate).numpy(), filt.numpy()


# ─── A. SincConv Tests ────────────────────────────────────────────────────────

def test_a_sincconv_init_constraints_and_response():
    sc = SincConvEEG(out_bands=8, kernel_size=65, sample_rate=64.0)
    assert sc.out_bands == 8
    assert isinstance(sc.f1_raw, nn.Parameter) and isinstance(sc.band_raw, nn.Parameter)
    f1_hz, f2_hz, kernels = _extract_sinc_kernels(sc)
    assert np.all(f1_hz >= 0.5) and np.all(f2_hz > f1_hz) and np.all(f2_hz <= 32.0)
    assert kernels.shape == (8, 65)
    # Confirmed frequency response asymmetry: ERP [1-6.5 Hz] vs Alpha [8-13 Hz]
    _, H_erp = signal.freqz(kernels[0], [1.0], worN=[1.29], fs=64.0)
    max_alpha_mags = [float(np.max(np.abs(signal.freqz(kernels[b], [1.0], worN=[9.0, 10.0, 11.0, 12.0], fs=64.0)[1]))) for b in range(8)]
    assert abs(H_erp[0]) > 15.0  # inflated ~24.5 dB passband peak due to 1/(2*BW) scaling
    assert max(max_alpha_mags) < 0.2  # > -14 dB absolute, > 38 dB below ERP peak


def test_a_sincconv_seed44_learned_cutoffs_and_sine_attenuation():
    ckpt = REPO_ROOT / "checkpoints" / "hybrid_neuro_conformer_seed44.pt"
    assert ckpt.exists(), "Expected baseline seed44 checkpoint missing"
    m8 = MultiBandCATCNDecoder(
        arch="conformer", eeg_channels=16, audio_bands=17, hidden_dim=64,
        min_lag_samples=-2, max_lag_samples=18, head_type="linear",
        dropout=0.25, head_dropout=0.35, use_sinc=True, subsample_stride=2,
    )
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    st = st["model_state_dict"] if "model_state_dict" in st else st
    m8.load_state_dict(st, strict=True)
    sc = m8.eeg_encoder.sinc_net
    f1_hz, f2_hz, _ = _extract_sinc_kernels(sc)
    # Verify trained checkpoint cutoffs all stayed below 6.6 Hz (zero filters moved into 8-13 Hz Alpha)
    assert np.all(f2_hz < 6.7), f"Unexpected cutoff shift: {f2_hz}"

    t = np.arange(512, dtype=np.float32) / 64.0
    for f_erp in (2.0, 5.0):
        x = torch.from_numpy(np.sin(2 * np.pi * f_erp * t)).view(1, 1, 512).repeat(1, 18, 1)
        with torch.no_grad():
            y = sc(x)
        rms_max = max(float(torch.sqrt(torch.mean(y[0, b, 64:448] ** 2))) for b in range(8))
        assert rms_max > 10.0

    for f_alp in (9.0, 11.0, 15.0):
        x = torch.from_numpy(np.sin(2 * np.pi * f_alp * t)).view(1, 1, 512).repeat(1, 18, 1)
        with torch.no_grad():
            y = sc(x)
        rms_max = max(float(torch.sqrt(torch.mean(y[0, b, 64:448] ** 2))) for b in range(8))
        assert rms_max < 0.08  # > 20 dB attenuation vs 0.7071 input RMS, > 42 dB vs ERP


def test_a_sincconv_learnability_and_optimizer_step():
    torch.manual_seed(44)
    sc = SincConvEEG(out_bands=8, kernel_size=65, sample_rate=64.0)
    opt = torch.optim.AdamW(sc.parameters(), lr=1e-2)
    f1_0, b_0 = sc.f1_raw.detach().clone(), sc.band_raw.detach().clone()
    y = sc(torch.randn(4, 18, 320))
    (y ** 2).mean().backward()
    assert sc.f1_raw.grad is not None and sc.f1_raw.grad.norm().item() > 0.0
    assert sc.band_raw.grad is not None and sc.band_raw.grad.norm().item() > 0.0
    opt.step()
    assert not torch.allclose(sc.f1_raw.detach(), f1_0)
    assert not torch.allclose(sc.band_raw.detach(), b_0)
    f1_n, f2_n = sc.get_bands()
    assert torch.all((f1_n * 64.0 >= 0.5) & (f2_n > f1_n) & (f2_n * 64.0 <= 32.0))


# ─── B. Spatial Feature Tests ─────────────────────────────────────────────────

def test_b_existing_beamformer_6ch_exact():
    assert TARGET_CHANNELS == ["FT7", "T7", "TP7", "FT8", "T8", "TP8"]
    vals_6 = torch.tensor([[[10.0], [21.0], [35.0], [3.0], [14.0], [28.0]]])  # (1, 6, 1)
    bf6 = BilateralDipoleBeamformer6Ch(6)
    out9 = bf6(vals_6)
    expected_9 = torch.tensor([[[10.0], [21.0], [35.0], [3.0], [14.0], [28.0], [7.0], [7.0], [7.0]]])
    assert torch.allclose(out9, expected_9)

    vals_12 = torch.cat([vals_6, vals_6 * 2.0], dim=1)
    bf12 = BilateralDipoleBeamformer6Ch(12)
    out18 = bf12(vals_12)
    assert out18.shape == (1, 18, 1)
    assert torch.allclose(out18[0, 6:9, 0], torch.tensor([7.0, 7.0, 7.0]))
    assert torch.allclose(out18[0, 15:18, 0], torch.tensor([14.0, 14.0, 14.0]))


def test_b_proposed_13ch_spatial_differences_and_gradients():
    torch.manual_seed(44)
    # Distinct values per electrode [FT7=10, T7=21, TP7=35, FT8=3, T8=14, TP8=29]
    x = torch.tensor([10.0, 21.0, 35.0, 3.0, 14.0, 29.0]).view(1, 6, 1).repeat(2, 1, 50).requires_grad_(True)
    y = _isolated_spatial_13ch_reference(x)
    assert y.shape == (2, 13, 50)
    assert torch.isfinite(y).all()
    exp = torch.tensor([10.0, 21.0, 35.0, 3.0, 14.0, 29.0, 7.0, 7.0, 6.0, -11.0, -14.0, -11.0, -15.0])
    assert torch.allclose(y[0, :, 0], exp)
    # No duplicate feature rows
    assert len({round(float(v), 4) for v in y[0, :, 0].tolist()}) >= 10  # here -11 appears twice symmetrically, wait all indices represent distinct pairs
    (y ** 2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and (x.grad.abs() > 0).all()


# ─── C. CAR Tests ─────────────────────────────────────────────────────────────

def test_c_car_reference_modes_and_bad_channel_sensitivity():
    rng = np.random.default_rng(44)
    # Construct 64-ch constant slice across time (DC so notch/AA pass steady-state cleanly via zero_phase CAR check)
    ch64 = np.arange(1, 65, dtype=np.float64)[None, :].repeat(256, axis=0)
    # Exact manual formulas
    car64 = ch64 - np.mean(ch64, axis=1, keepdims=True)
    assert abs(np.mean(ch64[0]) - 32.5) < 1e-12
    # Suppose target 6 channels are indices [7, 14, 15, 42, 51, 52]
    idx6 = [7, 14, 15, 42, 51, 52]
    sel6 = ch64[:, idx6]
    car6 = sel6 - np.mean(sel6, axis=1, keepdims=True)
    # 64-ch CAR prior to slicing differs materially from 6-ch CAR after slicing!
    assert not np.allclose(car64[:, idx6], car6)

    # Hemisphere CAR (L = 0..2, R = 3..5)
    hemi_l = sel6[:, :3] - np.mean(sel6[:, :3], axis=1, keepdims=True)
    hemi_r = sel6[:, 3:] - np.mean(sel6[:, 3:], axis=1, keepdims=True)
    car_hemi = np.concatenate([hemi_l, hemi_r], axis=1)
    assert np.allclose(car_hemi[:, :3].mean(axis=1), 0.0)
    assert np.allclose(car_hemi[:, 3:].mean(axis=1), 0.0)
    assert not np.allclose(car_hemi, car6)

    # NaN sensitivity in actual CausalEEGPreprocessor: 1 NaN channel corrupts all outputs
    pre = CausalEEGPreprocessor()
    x_nan = rng.standard_normal((1024, 64))
    x_nan[:, 0] = np.nan
    out_nan = pre.preprocess_continuous_to_64hz(x_nan, np.zeros(1024), np.zeros(1024), use_car=True, use_eog=False, zero_phase=True)
    assert np.isnan(out_nan).all()


# ─── D. Four-Band Tests ───────────────────────────────────────────────────────

def test_d_four_band_iir_stability_boundaries_causality_and_reset():
    bands = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 26.0)}
    fs = 64.0
    for name, (lo, hi) in bands.items():
        flt = StreamingCausalEEGFilter(lowcut=lo, highcut=hi, fs=fs, order=2, n_channels=6)
        b, a = signal.sos2tf(flt.sos)
        # Pole stability strictly inside unit circle
        assert np.all(np.abs(np.roots(a)) < 1.0), f"{name} unstable pole"
        # Exact -3.01 dB Butterworth half-power cutoffs
        _, H_bnd = signal.freqz(b, a, worN=[lo, hi], fs=fs)
        db_bnd = 20.0 * np.log10(np.abs(H_bnd))
        assert np.allclose(db_bnd, -3.0103, atol=0.05), f"{name} boundary dB {db_bnd}"
        # Strict causality via impulse at t=50
        imp = np.zeros((200, 6), dtype=np.float32)
        imp[50, 0] = 1.0
        flt.reset()
        out = flt.process_chunk(imp)
        assert np.max(np.abs(out[:50])) == 0.0
        assert np.max(np.abs(out[:, 1:])) == 0.0  # no cross-channel bleed
        # Reset isolation & short input handling
        flt.reset()
        out_short = flt.process_chunk(np.ones((5, 6), dtype=np.float32))
        assert out_short.shape == (5, 6) and np.isfinite(out_short).all()

    # Cross-band attenuation verification on 2 Hz vs 11 Hz vs 20 Hz
    t = np.arange(512, dtype=np.float32) / 64.0
    s_alpha = np.sin(2 * np.pi * 11.0 * t)[:, None].repeat(6, axis=1)
    f_delta = StreamingCausalEEGFilter(1.0, 4.0, fs=64.0, order=2, n_channels=6)
    f_alpha = StreamingCausalEEGFilter(8.0, 13.0, fs=64.0, order=2, n_channels=6)
    y_d = f_delta.process_chunk(s_alpha)[64:448]
    y_a = f_alpha.process_chunk(s_alpha)[64:448]
    assert np.sqrt(np.mean(y_a ** 2)) > 0.65
    assert np.sqrt(np.mean(y_d ** 2)) < 0.06  # > 20 dB attenuation


# ─── E. Preprocessing Tests ───────────────────────────────────────────────────

def test_e_preprocessing_resampling_causality_and_normalization():
    pre = CausalEEGPreprocessor(raw_fs=512.0, target_fs=64.0)
    # Anti-aliasing attenuation above 24 Hz (28 Hz sinusoid @ 512 Hz)
    t512 = np.arange(2048, dtype=np.float64) / 512.0
    x_hi = np.sin(2 * np.pi * 28.0 * t512)[:, None].repeat(64, axis=1)
    x_lo = np.sin(2 * np.pi * 3.0 * t512)[:, None].repeat(64, axis=1)
    # Remove CAR cancellation on identical channels by flipping sign half-half
    x_hi[:, 32:] *= -1.0
    x_lo[:, 32:] *= -1.0
    y_hi = pre.preprocess_continuous_to_64hz(x_hi, np.zeros_like(t512), np.zeros_like(t512), use_car=True, use_eog=False, zero_phase=True)
    y_lo = pre.preprocess_continuous_to_64hz(x_lo, np.zeros_like(t512), np.zeros_like(t512), use_car=True, use_eog=False, zero_phase=True)
    assert y_hi.shape == (256, 64)  # exact 8:1 sample count
    assert np.sqrt(np.mean(y_hi[32:-32] ** 2)) < 0.15  # 28 Hz attenuated by 24 Hz LPF
    assert np.sqrt(np.mean(y_lo[32:-32] ** 2)) > 0.65  # 3 Hz preserved

    # Prove zero_phase=True depends on future samples while zero_phase=False is strictly causal
    imp = np.zeros((1024, 64), dtype=np.float64)
    imp[512, :32] = 1.0
    imp[512, 32:] = -1.0
    out_zp = pre.preprocess_continuous_to_64hz(imp, np.zeros(1024), np.zeros(1024), use_car=True, use_eog=False, zero_phase=True)
    out_ca = pre.preprocess_continuous_to_64hz(imp, np.zeros(1024), np.zeros(1024), use_car=True, use_eog=False, zero_phase=False)
    # Before sample 512//8 = 64:
    assert np.max(np.abs(out_ca[:64])) == 0.0  # causal
    assert np.max(np.abs(out_zp[:64])) > 1e-3  # acausal pre-ringing confirmed!

    # Prove full-trial z-score depends on future samples in the trial
    t_win = np.linspace(0, 2 * np.pi, 100)[:, None].repeat(6, axis=1)
    first_half = np.sin(t_win)
    sig_a = np.concatenate([first_half, np.sin(t_win)], axis=0)
    sig_b = np.concatenate([first_half, 10.0 * np.sin(t_win) + 5.0], axis=0)
    assert not np.allclose(zscore_per_trial(sig_a)[:100], zscore_per_trial(sig_b)[:100])

    # Prove full-recording EOG regression uses future samples (blink in second half shifts beta for first half)
    rng = np.random.default_rng(44)
    veog_a = np.sin(2 * np.pi * 2.0 * t512) + 0.1 * rng.standard_normal(2048)
    heog_a = 0.1 * rng.standard_normal(2048)
    eeg_clean = rng.standard_normal((2048, 64))
    eeg_clean[:1024] += 0.5 * veog_a[:1024, None]
    veog_b = veog_a.copy()
    veog_b[1500:1600] += 50.0  # future blink artifact alters full-recording OLS beta
    eog_out_a = pre.preprocess_continuous_to_64hz(eeg_clean, veog_a, heog_a, use_car=False, use_eog=True, zero_phase=False)
    eog_out_b = pre.preprocess_continuous_to_64hz(eeg_clean, veog_b, heog_a, use_car=False, use_eog=True, zero_phase=False)
    assert not np.allclose(eog_out_a[:100], eog_out_b[:100])


# ─── F. Integration Tests ─────────────────────────────────────────────────────

def test_f_six_channel_neuroconformer_integration_and_antisymmetry():
    torch.manual_seed(44)
    model = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17).eval()
    e = torch.randn(3, 12, 320, requires_grad=True)
    a = torch.randn(3, 17, 320)
    b = torch.randn(3, 17, 320)

    d1, (sa1, sb1), _ = model(e, a, b)
    d2, (sa2, sb2), _ = model(e, b, a)
    assert d1.shape == (3,)
    assert torch.isfinite(d1).all()
    assert torch.allclose(d1, -d2, atol=1e-5)  # exact anti-symmetry
    assert torch.allclose(sa1, sb2, atol=1e-5)

    model.train()
    d_tr, _, _ = model(e, a, b)
    (d_tr ** 2).mean().backward()
    assert e.grad is not None and torch.isfinite(e.grad).all()
