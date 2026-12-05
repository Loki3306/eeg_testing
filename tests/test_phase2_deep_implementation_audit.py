"""
Phase 2 DEEP independent implementation audit (CPU-only, deterministic, fixed seeds).

Groups: A spatial maths | B spatial rank | C sinc maths | D frequency response | E branch isolation |
F constraints+gradients | G fusion maths | H branch contribution | I CAR invariants | J integration |
K numerical stability | L LOSO / leakage invariants | M Siamese anti-symmetry | N performance (static/dynamic)

Convention: tests assert the CONTRACT (what a correct implementation must do), defined before looking at
measured values. A confirmed defect is encoded as `xfail(strict=True)` with its finding ID, so
`pytest -rxX` lists confirmed bugs and `pytest --runxfail` shows the raw failures. Nothing is weakened to pass.
"""
from __future__ import annotations
import queue
import re
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy import signal
from torch.autograd import gradcheck
from torch.func import functional_call

REPO = Path(__file__).resolve().parents[1]
ISEF = REPO.parent / "ISEF_Project"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from configs.montage_config import DTU_SCALP_CHANNELS, TARGET_CHANNELS
from src.models.experimental.spatial_difference_6ch import SpatialDifference6Ch
from src.models.experimental.frequency_aware_eeg_encoder import (
    BandConstrainedSincFilter, FrequencyAwareEEGEncoder, PRESET_BANDS)
from src.models.experimental.six_channel_feature_encoder import (
    FrequencyBandAttentionFusion, SixChannelFeatureEncoder)
from src.models.neuro_conformer import ConformerBlock, NeuroConformerDecoder, SincConvEEG
from src.models.neuro_conformer_6ch import SixChannelNeuroConformerDecoder
from src.preprocessing.causal_eeg import CausalEEGPreprocessor
from src.preprocessing.experimental.car_config import apply_car_mode

FS = 64.0
TEST_FREQS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 15.0, 20.0, 25.0, 28.0, 30.0]
HAMMING65_TRANSITION_HZ = 3.3 / 65 * FS  # ~3.25 Hz, Harris/Oppenheim rule for a 65-tap Hamming FIR at fs=64
PAIRS = [(0, 3), (1, 4), (2, 5), (0, 1), (1, 2), (3, 4), (4, 5)]


def _kernels(fb: BandConstrainedSincFilter) -> np.ndarray:
    with torch.no_grad():
        return fb.build_kernels().double().numpy()


def _H(k: np.ndarray, f) -> np.ndarray:
    return np.abs(signal.freqz(k, [1.0], worN=np.atleast_1d(f), fs=FS)[1])


def _db(x):
    return 20 * np.log10(np.maximum(x, 1e-12))


# =============================== A. spatial mathematics ===============================

def test_A1_spatial_equations_independent_reference():
    g = torch.Generator().manual_seed(44)
    x = torch.randn(5, 6, 17, generator=g, dtype=torch.float64)
    FT7, T7, TP7, FT8, T8, TP8 = [x[:, i] for i in range(6)]
    expected = torch.stack([FT7, T7, TP7, FT8, T8, TP8,
                            FT7 - FT8, T7 - T8, TP7 - TP8,
                            FT7 - T7, T7 - TP7, FT8 - T8, T8 - TP8], dim=1)
    out = SpatialDifference6Ch("raw_plus_all_differences_13ch")(x)
    assert out.shape == (5, 13, 17) and out.dtype == torch.float64
    assert torch.equal(out, expected)  # exact, not allclose
    assert torch.equal(SpatialDifference6Ch("raw_plus_bilateral_9ch")(x), expected[:, :9])
    assert torch.equal(SpatialDifference6Ch("raw_6ch")(x), expected[:, :6])


def test_A2_spatial_pair_swap_is_detectable_with_nondegenerate_values():
    """Phase 1/2 tests used inputs where FT7-FT8 == T7-T8 (=7) and FT7-T7 == FT8-T8 (=-11); such inputs cannot
    detect swapped pairs. Here every feature is distinct, so a swap changes the output."""
    x = torch.tensor([3.0, 7.0, 13.0, 29.0, 41.0, 59.0], dtype=torch.float64).view(1, 6, 1)
    y = SpatialDifference6Ch("raw_plus_all_differences_13ch")(x)[0, :, 0]
    assert len(set(y.tolist())) == 13
    assert y.tolist() == [3, 7, 13, 29, 41, 59, -26, -34, -46, -4, -6, -12, -18]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_A3_spatial_edge_cases(dtype):
    m = SpatialDifference6Ch("raw_plus_all_differences_13ch")
    for B, T in [(1, 1), (1, 7), (256, 3), (3, 320)]:
        x = torch.randn(B, 6, T, dtype=dtype)
        y = m(x)
        assert y.shape == (B, 13, T) and y.dtype == dtype and y.device == x.device
    nc = torch.randn(4, 50, 6, dtype=dtype).transpose(1, 2)  # non-contiguous view
    assert not nc.is_contiguous()
    assert torch.equal(m(nc), m(nc.contiguous()))
    assert torch.count_nonzero(m(torch.zeros(2, 6, 9, dtype=dtype))) == 0
    assert m(torch.randn(6, 11, dtype=dtype)).shape == (13, 11)  # unbatched
    for bad in (torch.full((1, 6, 4), float("nan")), torch.full((1, 6, 4), float("inf"))):
        with pytest.raises(ValueError):
            m(bad.to(dtype))
    with pytest.raises(ValueError):
        m(torch.randn(1, 5, 4, dtype=dtype))  # missing channel
    with pytest.raises(ValueError):
        m(torch.randn(1, 6, 4, 2, dtype=dtype))


def test_A4_spatial_channel_order_validation_when_names_given():
    with pytest.raises(ValueError):
        SpatialDifference6Ch("raw_6ch", channel_names=["T7", "FT7", "TP7", "FT8", "T8", "TP8"])
    with pytest.raises(ValueError):
        SpatialDifference6Ch("raw_6ch")(torch.randn(1, 6, 4), channel_names=["FT7", "T7", "TP7", "T8", "FT8", "TP8"])


def test_A5_spatial_default_does_not_validate_order():
    """P3-04 (characterisation): with channel_names=None the module silently trusts the caller's ordering."""
    m = SpatialDifference6Ch("raw_plus_bilateral_9ch")
    x = torch.randn(1, 6, 4)
    swapped = x[:, [1, 0, 2, 3, 4, 5]]  # FT7<->T7 swapped, no error raised
    assert m(swapped).shape == (1, 9, 4)


@pytest.mark.parametrize("mode", ["raw_6ch", "raw_plus_bilateral_9ch", "raw_plus_all_differences_13ch"])
def test_A6_spatial_gradcheck_float64(mode):
    m = SpatialDifference6Ch(mode).double()
    x = torch.randn(2, 6, 5, dtype=torch.float64, requires_grad=True)
    assert gradcheck(lambda t: m(t), (x,), eps=1e-6, atol=1e-6, rtol=1e-4)


# =============================== B. rank / linear dependence ===============================

def _A(mode):
    return SpatialDifference6Ch(mode)(torch.eye(6, dtype=torch.float64).unsqueeze(0))[0].numpy()


def test_B1_transformation_matrix_rank_and_dependencies():
    A13 = _A("raw_plus_all_differences_13ch")
    expected = np.zeros((13, 6)); expected[:6] = np.eye(6)
    for r, (i, j) in enumerate(PAIRS):
        expected[6 + r, i], expected[6 + r, j] = 1, -1
    assert np.array_equal(A13, expected)
    assert np.array_equal(A13[:6], np.eye(6))                        # raw channels preserved unchanged
    assert np.linalg.matrix_rank(A13) == 6                           # 13 features, only 6 degrees of freedom
    assert np.linalg.matrix_rank(A13[6:]) == 5                       # 7 differences span only the zero-sum subspace
    assert np.allclose(A13[6:].sum(axis=1), 0) and np.allclose(A13[6:] @ np.ones(6), 0)  # blind to common mode
    assert len({tuple(r) for r in A13}) == 13                        # no duplicate rows
    sv = np.linalg.svd(A13, compute_uv=False)
    assert sv[0] / sv[-1] < 3.0                                      # well conditioned (measured 2.449)
    assert np.linalg.matrix_rank(_A("raw_plus_bilateral_9ch")) == 6


def test_B2_differences_are_reference_invariant():
    """(x_i-r)-(x_j-r)=x_i-x_j : derived features cannot depend on the common reference."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 6, 40, generator=g, dtype=torch.float64)
    r = torch.randn(2, 1, 40, generator=g, dtype=torch.float64)
    m = SpatialDifference6Ch("raw_plus_all_differences_13ch")
    assert torch.allclose(m(x)[:, 6:], m(x - r)[:, 6:], atol=1e-12)
    assert not torch.allclose(m(x)[:, :6], m(x - r)[:, :6])


# =============================== C. sinc filter mathematics ===============================

@pytest.mark.parametrize("preset", ["erp_alpha", "four_band"])
def test_C1_kernel_matches_independent_numpy_reference(preset):
    for name, (lo, hi) in PRESET_BANDS[preset].items():
        fb = BandConstrainedSincFilter(lo, hi, out_filters=4, kernel_size=65, sample_rate=FS)
        K = _kernels(fb)
        f1, f2 = [t.detach().double().numpy() / FS for t in fb.get_cutoffs_hz()]
        n = np.arange(-32, 33)
        win = np.hamming(65)
        for k in range(4):
            ideal = 2 * f2[k] * np.sinc(2 * f2[k] * n) - 2 * f1[k] * np.sinc(2 * f1[k] * n)  # np.sinc(x)=sin(pi x)/(pi x)
            h = ideal * win
            fc = 0.5 * (f1[k] + f2[k])
            h = h / np.sum(h * np.cos(2 * np.pi * fc * n))
            assert np.allclose(K[k], h, atol=2e-6), (preset, name, k, np.abs(K[k] - h).max())
            assert np.allclose(K[k], K[k][::-1], atol=1e-7)  # symmetric -> linear phase


@pytest.mark.parametrize("preset", ["erp_alpha", "four_band"])
def test_C2_unity_gain_at_subfilter_center_and_bounded_peak(preset):
    for name, (lo, hi) in PRESET_BANDS[preset].items():
        fb = BandConstrainedSincFilter(lo, hi, out_filters=4, sample_rate=FS)
        K = _kernels(fb)
        f1, f2 = [t.detach().double().numpy() for t in fb.get_cutoffs_hz()]
        for k in range(4):
            assert abs(_H(K[k], 0.5 * (f1[k] + f2[k]))[0] - 1.0) < 1e-3
        grid = np.linspace(0, 32, 2049)
        peak = max(_H(K[k], grid).max() for k in range(4))
        assert _db(peak) <= 3.0, f"{preset}:{name} peak {_db(peak):.2f} dB"  # legacy SincConv: +24.5 dB


def test_C3_legacy_gain_inflation_reproduced_and_removed():
    leg = SincConvEEG(8, 65, FS)
    with torch.no_grad():
        f1, f2 = leg.get_bands()
        t = leg.t_right.unsqueeze(0)
        hr = (torch.sin(2 * np.pi * f2.unsqueeze(1) * t) - torch.sin(2 * np.pi * f1.unsqueeze(1) * t)) / (np.pi * t)
        hc = 2 * (f2 - f1).unsqueeze(1)
        kk = torch.cat([torch.flip(hr, [1]), hc, hr], 1) * leg.window.unsqueeze(0)
        kk = (kk / (2 * (f2 - f1).unsqueeze(1) + 1e-8)).double().numpy()
    legacy_peak_db = max(_db(_H(k, np.linspace(1, 6.5, 100)).max()) for k in kk)
    assert legacy_peak_db > 20.0
    new = BandConstrainedSincFilter(1.0, 6.5, out_filters=8, sample_rate=FS)
    new_peak_db = max(_db(_H(k, np.linspace(1, 6.5, 100)).max()) for k in _kernels(new))
    assert new_peak_db < 3.0


def test_C4_white_noise_branch_balance_and_no_blowup():
    g = torch.Generator().manual_seed(44)
    x = torch.randn(1, 1, 16384, generator=g)
    rms = {}
    for preset in ("erp_alpha", "four_band"):
        for name, (lo, hi) in PRESET_BANDS[preset].items():
            with torch.no_grad():
                y = BandConstrainedSincFilter(lo, hi, out_filters=4, sample_rate=FS)(x)
            rms[(preset, name)] = float(y.pow(2).mean().sqrt())
    assert max(rms.values()) / min(rms.values()) < 3.0 and max(rms.values()) < 1.0 and min(rms.values()) > 0.05


# =============================== D/E. frequency response and branch isolation ===============================

def _measured_gain_per_subfilter(fb, f):
    t = np.arange(4096) / FS
    xs = torch.from_numpy(np.sin(2 * np.pi * f * t)).float().view(1, 1, -1)
    with torch.no_grad():
        ys = fb(xs)[0, :, 256:-256]
    return (ys.pow(2).mean(1).sqrt() / np.sqrt(0.5)).numpy()


@pytest.mark.parametrize("preset", ["erp_alpha", "four_band"])
def test_D1_implementation_matches_theoretical_response_per_subfilter(preset):
    """Catches padding/orientation/broadcast bugs: sine steady-state gain must equal |H(f)| of each kernel."""
    for name, (lo, hi) in PRESET_BANDS[preset].items():
        fb = BandConstrainedSincFilter(lo, hi, out_filters=4, sample_rate=FS)
        K = _kernels(fb)
        for f in TEST_FREQS:
            meas = _measured_gain_per_subfilter(fb, f)
            theo = np.array([_H(K[k], f)[0] for k in range(4)])
            assert np.allclose(meas, theo, atol=0.02 + 0.03 * theo), (preset, name, f, meas, theo)


@pytest.mark.parametrize("preset", [
    "erp_alpha",
    pytest.param("four_band", marks=pytest.mark.xfail(
        strict=True, reason="P2-04: Beta (13-26 Hz) sub-filters are 3.25 Hz wide (= 65-tap Hamming transition width); "
        "unity gain is only at each centre, leaving -5.9 dB dips at 16.25/19.5/22.75 Hz (spec: >= -3 dB).")),
])
def test_D2a_passband_coverage(preset):
    grid = np.arange(0.0, 32.01, 0.25)
    for name, (lo, hi) in PRESET_BANDS[preset].items():
        K = _kernels(BandConstrainedSincFilter(lo, hi, out_filters=4, sample_rate=FS))
        mx = np.max(np.stack([_H(k, grid) for k in K]), axis=0)
        inband = (grid >= lo + 0.75) & (grid <= hi - 0.75)
        assert _db(mx[inband]).min() >= -3.0, f"{preset}:{name} passband dip {_db(mx[inband]).min():.2f} dB"


@pytest.mark.parametrize("preset", ["erp_alpha", "four_band"])
def test_D2b_stopband_isolation(preset):
    grid = np.arange(0.0, 32.01, 0.25)
    for name, (lo, hi) in PRESET_BANDS[preset].items():
        K = _kernels(BandConstrainedSincFilter(lo, hi, out_filters=4, sample_rate=FS))
        mx = np.max(np.stack([_H(k, grid) for k in K]), axis=0)
        far = (grid <= lo - HAMMING65_TRANSITION_HZ) | (grid >= hi + HAMMING65_TRANSITION_HZ)
        far &= (grid > 0.0)
        assert _db(mx[far]).max() <= -30.0, f"{preset}:{name} stopband {_db(mx[far]).max():.2f} dB"


@pytest.mark.parametrize("preset", ["erp_alpha", "four_band"])
def test_E1_cross_branch_leakage_matrix(preset):
    bands = PRESET_BANDS[preset]
    fbs = {n: BandConstrainedSincFilter(lo, hi, out_filters=4, sample_rate=FS) for n, (lo, hi) in bands.items()}
    for f in TEST_FREQS:
        for n, (lo, hi) in bands.items():
            g = _measured_gain_per_subfilter(fbs[n], f).max()
            dist = max(lo - f, f - hi, 0.0)
            if dist >= HAMMING65_TRANSITION_HZ:
                assert _db(g) <= -30.0, f"{preset}/{n} leaks at {f} Hz: {_db(g):.1f} dB"
            if lo + 1.0 <= f <= hi - 1.0:
                assert _db(g) >= -3.0, f"{preset}/{n} fails to pass {f} Hz: {_db(g):.1f} dB"


@pytest.mark.xfail(strict=True, reason="P2-01: 65-tap Hamming FIR cannot reject DC/slow drift for bands starting at 1 Hz "
                   "(ERP max-subfilter DC gain -12.5 dB, Delta -8.1 dB). Requires upstream high-pass/detrend.")
@pytest.mark.parametrize("band", [("erp_alpha", "erp"), ("four_band", "delta")])
def test_E2_dc_rejection_contract(band):
    preset, name = band
    lo, hi = PRESET_BANDS[preset][name]
    K = _kernels(BandConstrainedSincFilter(lo, hi, out_filters=4, sample_rate=FS))
    assert max(_db(_H(k, 0.0)[0]) for k in K) <= -20.0


# =============================== F. constraints and gradients ===============================

def test_F1_cutoff_constraints_hold_for_extreme_raw_parameters():
    for lo, hi in [(1.0, 6.5), (1.0, 4.0), (8.0, 13.0), (13.0, 26.0)]:
        fb = BandConstrainedSincFilter(lo, hi, out_filters=4, sample_rate=FS)
        for a in (-60.0, -8.0, 0.0, 8.0, 60.0):
            for b in (-60.0, -8.0, 0.0, 8.0, 60.0):
                with torch.no_grad():
                    fb.f1_raw.fill_(a); fb.band_raw.fill_(b)
                    f1, f2 = fb.get_cutoffs_hz()
                    K = fb.build_kernels()
                assert torch.all(f1 >= lo - 1e-5) and torch.all(f2 <= hi + 1e-5) and torch.all(f2 <= FS / 2)
                assert torch.all(f2 - f1 >= fb.min_bw_hz - 1e-4) and torch.isfinite(K).all()
                assert float(K.abs().max()) < 10.0, (lo, hi, a, b, float(K.abs().max()))


def test_F2_invalid_configurations_rejected():
    with pytest.raises(ValueError):
        BandConstrainedSincFilter(8.0, 32.0, sample_rate=FS)       # at Nyquist
    with pytest.raises(ValueError):
        BandConstrainedSincFilter(8.0, 8.2, sample_rate=FS)        # narrower than min bandwidth
    with pytest.raises(ValueError):
        FrequencyAwareEEGEncoder(band_preset="nope")


@pytest.mark.xfail(strict=True, reason="P3-02: negative band_min_hz accepted -> negative cutoffs possible; no positivity validation")
def test_F3_negative_lower_edge_rejected():
    with pytest.raises(ValueError):
        BandConstrainedSincFilter(-1.0, 4.0, sample_rate=FS)


def test_F4_sinc_gradcheck_float64_wrt_cutoffs_and_input():
    fb = BandConstrainedSincFilter(8.0, 13.0, out_filters=2, kernel_size=17, sample_rate=FS).double()
    f1 = fb.f1_raw.detach().clone().requires_grad_(True)
    bw = fb.band_raw.detach().clone().requires_grad_(True)
    x = torch.randn(1, 2, 24, dtype=torch.float64, requires_grad=True)
    fn = lambda a, b, c: functional_call(fb, {"f1_raw": a, "band_raw": b}, (c,))
    assert gradcheck(fn, (f1, bw, x), eps=1e-6, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("preset", ["erp_alpha", "four_band"])
def test_F5_all_parameters_receive_finite_nonzero_gradients_and_optimizer_moves_cutoffs(preset):
    torch.manual_seed(44)
    enc = FrequencyAwareEEGEncoder(6, 16, preset, n_sinc_filters=4)
    enc.train()
    before = {n: p.detach().clone() for n, p in enc.named_parameters()}
    opt = torch.optim.AdamW(enc.parameters(), lr=1e-2)
    (enc(torch.randn(8, 6, 128)) ** 2).mean().backward()
    for n, p in enc.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
        assert p.grad.abs().sum() > 0, f"zero gradient: {n}"
    opt.step()
    for b in enc.band_names:
        assert not torch.equal(enc.branches[b].filterbank.f1_raw, before[f"branches.{b}.filterbank.f1_raw"])
        f1, f2 = enc.branches[b].filterbank.get_cutoffs_hz()
        lo, hi = enc.band_ranges[b]
        assert torch.all(f1 >= lo) and torch.all(f2 <= hi)


@pytest.mark.xfail(strict=True, reason="P1-02: centered symmetric FIR (padding=K//2) uses 32 future samples (500 ms look-ahead); "
                   "the model cannot be called causal. Legacy SincConvEEG has the identical property.")
def test_F6_causality_contract():
    fb = BandConstrainedSincFilter(8.0, 13.0, sample_rate=FS)
    x0 = torch.zeros(1, 1, 256); x1 = x0.clone(); x1[0, 0, 200] = 1.0
    with torch.no_grad():
        d = (fb(x1) - fb(x0)).abs()[0].max(0).values
    assert torch.nonzero(d > 1e-9).min().item() >= 200


def test_F7_lookahead_is_exactly_half_kernel_and_legacy_matches():
    fb = BandConstrainedSincFilter(8.0, 13.0, sample_rate=FS)
    x0 = torch.zeros(1, 1, 256); x1 = x0.clone(); x1[0, 0, 200] = 1.0
    with torch.no_grad():
        first = torch.nonzero((fb(x1) - fb(x0)).abs()[0].max(0).values > 1e-9).min().item()
        leg = SincConvEEG(8, 65, FS)
        first_leg = torch.nonzero((leg(x1) - leg(x0)).abs()[0].max(0).values > 1e-9).min().item()
    assert 200 - first == 32 and 200 - first_leg == 32


# =============================== G. fusion mathematics ===============================

def _enc(strategy, **kw):
    torch.manual_seed(44)
    return SixChannelFeatureEncoder("raw_plus_all_differences_13ch", "four_band", strategy, 64,
                                    channel_names=TARGET_CHANNELS, **kw)


def test_G1_reported_parameter_counts():
    counts = {s: sum(p.numel() for p in _enc(s).parameters()) for s in ("concat", "learned_weights", "band_attention")}
    assert counts == {"concat": 75168, "learned_weights": 58660, "band_attention": 75493}


def test_G2_learned_weights_axis_and_manual_recomputation():
    enc = _enc("learned_weights").eval()
    assert enc.frequency.fusion_logits.shape == (4,)  # one global weight per band (not per sample/channel/time)
    x = torch.randn(3, 6, 128)
    with torch.no_grad():
        out, d = enc(x, return_diagnostics=True)
        w = torch.softmax(enc.frequency.fusion_logits, 0)
        manual = sum(w[i] * d["branch_embeddings"][n] for i, n in enumerate(enc.frequency.band_names))
    assert abs(float(w.sum()) - 1.0) < 1e-6 and torch.allclose(out, manual, atol=1e-6)


def test_G3_concat_equals_projection_of_channel_concatenation():
    enc = _enc("concat").eval()
    x = torch.randn(2, 6, 128)
    with torch.no_grad():
        out, d = enc(x, return_diagnostics=True)
        manual = enc.frequency.concat_proj(torch.cat([d["branch_embeddings"][n] for n in enc.frequency.band_names], dim=1))
    assert torch.allclose(out, manual, atol=1e-6)


def test_G4_band_attention_axis_permutation_and_collapse():
    torch.manual_seed(44)
    fus = FrequencyBandAttentionFusion(16).eval()
    embs = [torch.randn(2, 16, 9) for _ in range(4)]
    with torch.no_grad():
        p, w = fus(embs)
        perm = [2, 0, 3, 1]
        p2, w2 = fus([embs[i] for i in perm])
    assert p.shape == (2, 16, 9) and abs(float(w.sum()) - 1.0) < 1e-5
    assert torch.allclose(p, p2, atol=1e-5)                          # permutation invariant: fusion has no band identity
    assert torch.allclose(w[perm], w2, atol=1e-5)
    same = torch.randn(2, 16, 9)
    with torch.no_grad():
        ps, ws = fus([same.clone() for _ in range(4)])
    assert torch.allclose(ws, torch.full((4,), 0.25), atol=1e-5)
    for scale in (10, 50, 200):
        big = [torch.randn(2, 16, 9) for _ in range(4)]; big[0] = big[0] * scale
        with torch.no_grad():
            _, wb = fus(big)
        assert float(wb.max()) < 0.9, f"attention collapse at scale {scale}: {wb.tolist()}"


def test_G5_band_attention_gradcheck_float64():
    torch.manual_seed(3)
    fus = FrequencyBandAttentionFusion(8, num_heads=2).double().eval()
    ins = [torch.randn(2, 8, 3, dtype=torch.float64, requires_grad=True) for _ in range(4)]
    assert gradcheck(lambda a, b, c, d: fus([a, b, c, d])[0], tuple(ins), eps=1e-6, atol=1e-5, rtol=1e-3)


@pytest.mark.xfail(strict=True, reason="P3-01: in band_attention mode the inner learned-weights fusion is computed but unused; "
                   "frequency.fusion_logits never receives a gradient (dead parameter; DDP would raise on unused parameters).")
def test_G6_no_dead_parameters_in_band_attention_mode():
    enc = _enc("band_attention").train()
    (enc(torch.randn(4, 6, 128)) ** 2).mean().backward()
    dead = [n for n, p in enc.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert dead == [], dead


# =============================== H. branch contribution / gradient flow ===============================

@pytest.mark.parametrize("strategy", ["concat", "learned_weights", "band_attention"])
def test_H1_every_branch_receives_gradient_and_influences_output(strategy):
    enc = _enc(strategy).train()
    x = torch.randn(8, 6, 160, requires_grad=True)
    out = enc(x)
    (out ** 2).mean().backward()
    for b in enc.frequency.band_names:
        gn = sum(float(p.grad.norm()) ** 2 for p in enc.frequency.branches[b].parameters() if p.grad is not None) ** 0.5
        assert gn > 1e-4, (strategy, b, gn)
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_H2_single_band_signal_reaches_output_through_its_branch():
    enc = _enc("learned_weights").eval()
    t = np.arange(640) / FS
    centers = {"delta": 2.5, "theta": 6.0, "alpha": 10.5, "beta": 19.5}
    outs = {}
    for b, f in centers.items():
        x = torch.from_numpy(np.sin(2 * np.pi * f * t)).float().view(1, 1, -1).repeat(1, 6, 1) * torch.tensor([1, .8, .6, -1, -.8, -.6]).view(1, 6, 1)
        with torch.no_grad():
            o, d = enc(x, return_diagnostics=True)
        rms = {n: float(d["branch_filtered"][n][..., 64:-64].pow(2).mean().sqrt()) for n in enc.frequency.band_names}
        assert max(rms, key=rms.get) == b, (b, rms)
        outs[b] = o
    keys = list(outs)
    for i in range(4):
        for j in range(i + 1, 4):
            assert not torch.allclose(outs[keys[i]], outs[keys[j]], atol=1e-4)


# =============================== I. CAR invariants ===============================

NAMES = [DTU_SCALP_CHANNELS[i] for i in range(64)]
IDX6 = [NAMES.index(c) for c in TARGET_CHANNELS]


def _x64(seed=44, T=256):
    return np.random.default_rng(seed).standard_normal((T, 64))


def test_I1_car_modes_exact_against_independent_calculation():
    x = _x64()
    a = apply_car_mode(x, "64ch_then_select", NAMES).astype(np.float64)
    assert np.allclose(a, (x - x.mean(1, keepdims=True))[:, IDX6], atol=1e-6)
    b = apply_car_mode(x, "6ch_car", NAMES).astype(np.float64)
    assert np.allclose(b, x[:, IDX6] - x[:, IDX6].mean(1, keepdims=True), atol=1e-6) and np.allclose(b.mean(1), 0, atol=1e-6)
    h = apply_car_mode(x, "hemisphere_car", NAMES).astype(np.float64)
    assert np.allclose(h[:, :3].mean(1), 0, atol=1e-6) and np.allclose(h[:, 3:].mean(1), 0, atol=1e-6)
    assert np.allclose(apply_car_mode(x, "none", NAMES), x[:, IDX6].astype(np.float32))
    for out in (a, b, h):
        assert out.shape == (256, 6)
    # channel order preserved
    marked = np.zeros((10, 64)); marked[:, IDX6] = np.arange(1, 7)
    assert np.allclose(apply_car_mode(marked, "none", NAMES), np.tile(np.arange(1, 7), (10, 1)))


def test_I2_reduction_axis_is_channels_not_time():
    x = _x64(T=300)
    b = apply_car_mode(x, "6ch_car", NAMES)
    assert np.allclose(b.mean(axis=1), 0, atol=1e-6) and not np.allclose(b.mean(axis=0), 0, atol=1e-3)


def test_I3_six_channel_car_is_invariant_to_prior_64ch_car():
    x = _x64()
    prior = x - x.mean(1, keepdims=True)
    assert np.allclose(apply_car_mode(x, "6ch_car", NAMES), apply_car_mode(prior, "6ch_car", NAMES), atol=1e-5)
    assert np.allclose(apply_car_mode(x, "hemisphere_car", NAMES), apply_car_mode(prior, "hemisphere_car", NAMES), atol=1e-5)


def test_I4_exp54_arms_differ_only_by_common_mode_and_difference_features_identical():
    x = _x64()
    a = apply_car_mode(x, "64ch_then_select", NAMES).astype(np.float64)
    b = apply_car_mode(x, "6ch_car", NAMES).astype(np.float64)
    gap = a - b
    assert np.allclose(gap, gap[:, :1], atol=1e-5)                    # identical across all six channels
    da = np.stack([a[:, i] - a[:, j] for i, j in PAIRS], 1)
    db_ = np.stack([b[:, i] - b[:, j] for i, j in PAIRS], 1)
    assert np.allclose(da, db_, atol=1e-5)
    assert np.linalg.matrix_rank(b, tol=1e-4) == 5                    # 6ch_car makes the six raw channels rank 5 (float32 data -> tol 1e-4)


def test_I5_car_commutes_with_stage1_so_it_can_be_applied_after_decimation():
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((4096, 64)); veog = rng.standard_normal(4096); heog = rng.standard_normal(4096)
    pre = CausalEEGPreprocessor()
    car_first = pre.preprocess_continuous_to_64hz(raw, veog, heog, use_car=True, use_eog=True, zero_phase=True)
    car_last = pre.preprocess_continuous_to_64hz(raw, veog, heog, use_car=False, use_eog=True, zero_phase=True)
    car_last = car_last - car_last.mean(1, keepdims=True)
    assert np.abs(car_first - car_last).max() < 1e-5


def test_I6_nonfinite_rejected_and_bad_channel_contamination_quantified():
    x = _x64(); bad = x.copy(); bad[3, 0] = np.nan
    with pytest.raises(ValueError):
        apply_car_mode(bad, "6ch_car", NAMES)
    noisy = np.zeros((2000, 64)); noisy[:, IDX6[1]] = np.random.default_rng(0).standard_normal(2000) * 100.0
    out6 = apply_car_mode(noisy, "6ch_car", NAMES)
    out64 = apply_car_mode(noisy, "64ch_then_select", NAMES)
    leak6 = out6[:, 0].std() / 100.0; leak64 = out64[:, 0].std() / 100.0
    assert np.isclose(leak6, 1 / 6, atol=0.01) and np.isclose(leak64, 1 / 64, atol=0.005)
    assert 9.0 < leak6 / leak64 < 12.0                                 # one noisy electrode leaks ~10.7x more into the others


@pytest.mark.xfail(strict=True, reason="P2-03: '64ch_then_select' does not verify 64 columns; with >64 columns (e.g. EXG) it silently "
                   "averages every column instead of the 64 scalp channels.")
def test_I7_64ch_mode_rejects_non_64_column_input():
    rng = np.random.default_rng(1)
    xx = rng.standard_normal((50, 70)); nn_ = NAMES + [f"EXG{i}" for i in range(6)]
    with pytest.raises(ValueError):
        apply_car_mode(xx, "64ch_then_select", nn_)


def test_I8_default_preprocessor_unchanged():
    import inspect
    src = inspect.getsource(CausalEEGPreprocessor.preprocess_continuous_to_64hz)
    assert "use_car: bool = True" in src and "zero_phase: bool = False" in src


# =============================== J. integration ===============================

class _EncPlusConformer(nn.Module):
    """Test-local adapter: Phase 2 feature encoder + the production 2-block Conformer (the Phase 2 encoder has none)."""
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.conf = nn.Sequential(*[ConformerBlock(d_model=64, num_heads=4, ffn_dim=128, conv_kernel=31,
                                                   dropout=0.25, use_diff_attn=True) for _ in range(2)])

    def forward(self, x):
        return self.conf(self.enc(x).transpose(1, 2)).transpose(1, 2)


def _decoder(strategy="learned_weights"):
    torch.manual_seed(44)
    dec = NeuroConformerDecoder(eeg_channels=16, audio_bands=17, d_model=64, ffn_dim=128, dropout=0.25, head_dropout=0.35)
    dec.eeg_encoder = _EncPlusConformer(_enc(strategy))
    return dec


@pytest.mark.parametrize("strategy", ["concat", "learned_weights", "band_attention"])
def test_J1_full_pipeline_forward_backward_step_forward(strategy):
    dec = _decoder(strategy).train()
    opt = torch.optim.AdamW(dec.parameters(), lr=1e-3)
    e, a, b = torch.randn(4, 6, 320), torch.randn(4, 17, 320), torch.randn(4, 17, 320)
    d, _, (ze, za, zb) = dec(e, a, b)
    assert d.shape == (4,) and ze.shape == za.shape == zb.shape == (4, 64, 160)
    (d ** 2).mean().backward()
    nograd = [n for n, p in dec.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    sp_head = [n for n in nograd if n.startswith("spatial_head")]           # SpatialDirectionHead unused when return_spatial=False
    unexpected = [n for n in nograd if not n.startswith("spatial_head")]
    expected_dead = ["eeg_encoder.enc.frequency.fusion_logits"] if strategy == "band_attention" else []
    assert sorted(unexpected) == expected_dead, unexpected
    opt.step()
    dec.eval()
    with torch.no_grad():
        d2, _, _ = dec(e, a, b)
    assert torch.isfinite(d2).all()


def test_J2_encoder_contract_shapes_channel_order_and_no_double_normalisation():
    enc = _enc("learned_weights").eval()
    x = torch.randn(2, 6, 320)
    with torch.no_grad():
        out, d = enc(x, return_diagnostics=True)
    assert d["spatial_feature_names"] == TARGET_CHANNELS + ["FT7-FT8", "T7-T8", "TP7-TP8", "FT7-T7", "T7-TP7", "FT8-T8", "T8-TP8"]
    assert d["spatial_features"].shape == (2, 13, 320) and out.shape == (2, 64, 160)
    assert torch.equal(d["spatial_features"][:, :6], x)               # raw channels pass through untouched (no normalisation inside)
    for n in enc.frequency.band_names:
        assert d["branch_filtered"][n].shape == (2, 13 * 4, 320) and d["branch_embeddings"][n].shape == (2, 64, 160)


def test_J3_four_dim_input_applies_sinc_to_prefiltered_bands_documented_double_filtering():
    """INFO-04: (B,K,6,T) input is band-split upstream and then filtered again by each branch's sinc bank."""
    enc = _enc("learned_weights").eval()
    t = np.arange(640) / FS
    s = torch.from_numpy(np.sin(2 * np.pi * 10.5 * t)).float().view(1, 1, 1, -1).repeat(1, 4, 6, 1)
    with torch.no_grad():
        _, d = enc(s, return_diagnostics=True)
    rms = {n: float(d["branch_filtered"][n][..., 64:-64].pow(2).mean().sqrt()) for n in enc.frequency.band_names}
    assert rms["alpha"] > 10 * max(rms["delta"], rms["theta"], rms["beta"])


def test_J4_no_inplace_corruption_or_input_mutation():
    enc = _enc("band_attention").train()
    x = torch.randn(2, 6, 128); ref = x.clone()
    enc(x)
    assert torch.equal(x, ref)


def test_J5_production_model_unchanged_and_experimental_not_imported_by_production():
    torch.manual_seed(44)
    m = SixChannelNeuroConformerDecoder(12, 17)
    assert sum(p.numel() for p in m.parameters()) > 0
    root = REPO
    offenders = []
    for p in list((root / "src").rglob("*.py")) + list((root / "scripts").rglob("*.py")) + list((root / "configs").rglob("*.py")):
        s = str(p)
        if "experimental" in s or "experiments" in s:
            continue
        if re.search(r"import .*experimental|from .*experimental", p.read_text(encoding="utf-8", errors="ignore")):
            offenders.append(s)
    assert offenders == []


# =============================== K. numerical stability ===============================

@pytest.mark.parametrize("scale", [1e-8, 1e-3, 1.0, 1e3, 1e6])
def test_K1_scale_robustness_finite_outputs_and_gradients(scale):
    enc = _enc("band_attention").train()
    x = (torch.randn(4, 6, 160) * scale).requires_grad_(True)
    out = enc(x)
    out.pow(2).mean().backward()
    assert torch.isfinite(out).all() and torch.isfinite(x.grad).all()


def test_K2_constant_zero_and_highfrequency_inputs_finite():
    enc = _enc("learned_weights").eval()
    t = np.arange(320) / FS
    inputs = [torch.zeros(2, 6, 320), torch.full((2, 6, 320), 5.0),
              torch.from_numpy(np.sin(2 * np.pi * 31.9 * t)).float().view(1, 1, -1).repeat(2, 6, 1)]
    for x in inputs:
        with torch.no_grad():
            assert torch.isfinite(enc(x)).all()


def test_K3_float32_vs_float64_agreement():
    enc = _enc("learned_weights").eval()
    x = torch.randn(2, 6, 160)
    with torch.no_grad():
        o32 = enc(x)
        enc64 = _enc("learned_weights").double().eval()
        o64 = enc64(x.double())
    assert torch.allclose(o32.double(), o64, atol=2e-3, rtol=2e-3)


def test_K4_determinism_with_and_without_deterministic_algorithms():
    enc = _enc("band_attention").eval()
    x = torch.randn(2, 6, 160)
    try:
        torch.use_deterministic_algorithms(True)
        with torch.no_grad():
            a, b = enc(x), enc(x)
    finally:
        torch.use_deterministic_algorithms(False)
    assert torch.equal(a, b)  # bitwise on this CPU/torch build only; NOT a cross-hardware guarantee


def test_K5_gradcheck_full_encoder_float64():
    for strat in ("learned_weights", "band_attention"):
        torch.manual_seed(5)
        enc = SixChannelFeatureEncoder("raw_plus_all_differences_13ch", "erp_alpha", strat, 4, n_sinc_filters=2,
                                       dropout=0.0, channel_names=TARGET_CHANNELS).double().eval()
        x = torch.randn(1, 6, 20, dtype=torch.float64, requires_grad=True)
        assert gradcheck(lambda t: enc(t), (x,), eps=1e-6, atol=1e-4, rtol=1e-3), strat


# =============================== L. LOSO / leakage invariants ===============================

def _synthetic_subjects(n_sub=4, n_tr=12, T=400):
    rng = np.random.default_rng(0)
    subj, gam = {}, {}
    for s in range(1, n_sub + 1):
        sid = f"S{s}"; subj[sid] = []
        for k in range(n_tr):
            fa, fb = f"{sid}_t{k}_a.wav", f"{sid}_t{k}_b.wav"
            gam[fa] = rng.standard_normal((17, T)).astype(np.float32); gam[fb] = rng.standard_normal((17, T)).astype(np.float32)
            subj[sid].append({"trial_index": k, "eeg": rng.standard_normal((T, 16)).astype(np.float32),
                              "fa": fa, "fb": fb, "dir": 1.0, "min_len": T})
    return subj, gam


def test_L1_loso_fold_construction_real_worker_code(monkeypatch):
    import scripts.reproduce_neuroconformer as rn
    subj, gam = _synthetic_subjects()
    seen = []

    def fake(*a, **k):
        b = k["gpu_bank_bundle"]; te = list(a[8].keys())[0]
        seen.append((te, [t["gid"] for t in b["tr_trials"]], [t["gid"] for t in b["va_trials"]]))
        return {"subject_accuracies": {te: {"tier1_zero_shot_5s": 0.0, "tier4_sticky_gated_5s": 0.0}}, "profile_timings": {}}, {}

    monkeypatch.setattr(rn, "train_and_evaluate_split", fake)
    args = {"seed": 44, "window_sec": 5.0, "hop_sec": 2.0}
    q = queue.SimpleQueue()
    rn._loso_gpu_worker(0, ["S1", "S3"], list(subj), subj, gam, args, q)
    assert len(seen) == 2
    for te, tr, va in seen:
        te_idx = int(te[1:]) - 1
        subject_of = lambda g: g // 12
        assert all(subject_of(g) != te_idx for g in tr + va), "held-out subject trial in train/val"
        assert set(tr).isdisjoint(va)
        assert all(g % 12 % 10 == 0 for g in va) and all(g % 12 % 10 != 0 for g in tr)
        assert {subject_of(g) for g in tr + va} == set(range(4)) - {te_idx}
        assert len(tr) + len(va) == 3 * 12


def test_L2_gpu_bank_gather_is_value_exact_and_not_mutated_by_augmentation():
    from src.training.neuroconformer_pipeline import _gather_from_bank
    rng = np.random.default_rng(2)
    eb = torch.from_numpy(rng.standard_normal((5, 500, 16)).astype(np.float32))
    ab = torch.from_numpy(rng.standard_normal((7, 17, 500)).astype(np.float32))
    g = torch.tensor([0, 3, 4]); a = torch.tensor([1, 6, 2]); b = torch.tensor([5, 0, 3]); s = torch.tensor([0, 111, 180])
    bx, ya, yb = _gather_from_bank(eb, ab, g, a, b, s, torch.arange(320).unsqueeze(0))
    for i in range(3):
        assert torch.equal(bx[i], eb[g[i], s[i]:s[i] + 320].T)
        assert torch.equal(ya[i], ab[a[i], :, s[i]:s[i] + 320])
        assert torch.equal(yb[i], ab[b[i], :, s[i]:s[i] + 320])
    eb0, ab0 = eb.clone(), ab.clone()
    bx[:, 2] = 0; ya[:, 3] = 0; yb[:, :, 10:26] = 0
    assert torch.equal(eb, eb0) and torch.equal(ab, ab0)


def test_L3_experiment46_runs_from_scratch_no_checkpoint_default():
    src = (REPO / "scripts" / "reproduce_neuroconformer.py").read_text(encoding="utf-8")
    assert re.search(r'--checkpoint-path".*default=None', src)


@pytest.mark.xfail(strict=True, reason="P0-01: seed44.pt (init of Exp43 A/B and Exp44 B) was trained by train_multiband_catcn.py on the first 80% of "
                   "trials of ALL 18 subjects (loop `for p in all_paths`, `idx < split_idx`), i.e. it has seen labelled trials of every "
                   "later 'held-out' subject. Transfer arms are not strict LOSO.")
def test_L4_transfer_checkpoint_provenance_is_subject_disjoint():
    train_src_path = ISEF / "scripts" / "verify_baseline" / "training" / "train_multiband_catcn.py"
    if not train_src_path.exists():
        pytest.skip("ISEF_Project not available")
    s = train_src_path.read_text(encoding="utf-8", errors="ignore")
    pooled_over_subjects = "for p in all_paths" in s and "idx < split_idx" in s
    uses_ckpt = "load_compatible_weights_from_8ch" in (REPO / "scripts" / "train_dtu_6ch_experiment43.py").read_text(encoding="utf-8")
    assert not (pooled_over_subjects and uses_ckpt)


@pytest.mark.xfail(strict=True, reason="P3-05: prepare_exp54_car.py declares negative controls 'mismatched_trial' and 'label_perm' that "
                   "train_and_evaluate_split (the Exp46/55 evaluator) does not implement (only zero_eeg, shuffled_eeg_time, swap_ab).")
def test_L5_prep_specs_reference_only_controls_that_exist_in_the_evaluator():
    ev = (REPO / "src" / "training" / "neuroconformer_pipeline.py").read_text(encoding="utf-8")
    implemented = {m for m in ("zero_eeg", "shuffled_eeg_time", "swap_ab") if f'"{m}"' in ev}
    assert implemented == {"zero_eeg", "shuffled_eeg_time", "swap_ab"}
    spec = (REPO / "scripts" / "experiments" / "prepare_exp54_car.py").read_text(encoding="utf-8")
    declared = set(re.findall(r'"(zero_eeg|shuffled_eeg_time|swap_ab|mismatched_trial|label_perm)"', spec))
    missing = declared - implemented
    assert missing == set(), f"spec declares controls absent from train_and_evaluate_split: {sorted(missing)}"


def test_L6_leaky_zscore_and_eog_are_within_subject_not_cross_subject():
    """Normalisation statistics are per-trial / per-recording (no pooling across subjects) -> no cross-subject leakage."""
    from src.preprocessing.causal_eeg import zscore_per_trial
    a = np.random.default_rng(0).standard_normal((300, 6)); b = np.random.default_rng(1).standard_normal((300, 6)) * 9 + 4
    assert np.allclose(zscore_per_trial(a), zscore_per_trial(np.concatenate([a], 0)))
    za = zscore_per_trial(a); assert np.allclose(za.mean(0), 0, atol=1e-6) and np.allclose(za.std(0), 1, atol=1e-3)
    assert not np.allclose(zscore_per_trial(a), zscore_per_trial(b))


# =============================== M. Siamese anti-symmetry ===============================

def test_M1_antisymmetry_holds_with_phase2_encoder_swapped_in():
    dec = _decoder("learned_weights").eval()
    e, a, b = torch.randn(3, 6, 320), torch.randn(3, 17, 320), torch.randn(3, 17, 320)
    with torch.no_grad():
        d1, _, _ = dec(e, a, b); d2, _, _ = dec(e, b, a)
    assert torch.allclose(d1, -d2, atol=1e-5)


# =============================== N. performance (dynamic checks of static findings) ===============================

@pytest.mark.xfail(strict=True, reason="P2-02: SixChannelFeatureEncoder.forward always requests diagnostics; FrequencyAwareEEGEncoder builds "
                   "w_dict with float(...cpu()) and cutoff .cpu() copies on EVERY forward (host syncs on CUDA).")
def test_N1_forward_without_diagnostics_does_no_host_transfers(monkeypatch):
    enc = _enc("learned_weights").eval()
    calls = {"n": 0}
    orig = torch.Tensor.cpu
    def counting(self, *a, **k):
        calls["n"] += 1
        return orig(self, *a, **k)
    monkeypatch.setattr(torch.Tensor, "cpu", counting)
    with torch.no_grad():
        enc(torch.randn(2, 6, 128))
    assert calls["n"] == 0, f"{calls['n']} .cpu() calls inside a plain forward"


def test_N2_memory_estimates_B512():
    B, T = 512, 320
    sinc_mb_all = 4 * 13 * 4 * T * B * 4 / 2**20
    stem_mb_all = 4 * 64 * (T // 2) * B * 4 / 2**20
    assert abs(sinc_mb_all - 130.0) < 1.0 and abs(stem_mb_all - 80.0) < 1.0   # activations per forward, fp32, before autograd saves
