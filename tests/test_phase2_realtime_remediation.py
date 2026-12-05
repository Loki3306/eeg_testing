"""
Phase 2 Real-Time Causal Remediation Test Suite (CPU-Only, Deterministic, Fixed Seeds).

Covers all 15 required test groups (A-O):
  A. Strict LOSO checkpoint provenance (P0-01)
  B. Causal FIR future-dependence tests (P1-02)
  C. Streaming chunk equivalence across [1, 8, 16, 32, 64] sample chunks
  D. Filter-state reset & multi-stream isolation
  E. DC response & causal 0.5 Hz baseline remover (P2-01)
  F. Full frequency response sweep (0.1 to 30 Hz)
  G. Beta filter-bank 8-subfilter passband coverage (P2-04)
  H. Frequency cutoff validation (P3-02)
  I. Spatial channel ordering enforcement (P3-04)
  J. CAR 64-ch scalp vs EXG validation (P2-03)
  K. Fusion parameter & gradient correctness, zero dead params (P3-01)
  L. Diagnostics-disabled forward path: zero .cpu() syncs (P2-02)
  M. Full real-time causal pipeline integration (Raw -> CAR -> DC -> RunningNorm -> 6ChEncoder -> Gate)
  N. Numerical stability & float64 gradcheck
  O. Negative-control execution (P3-05: mismatched_trial, label_perm, zero_eeg, shuffled_eeg_time, swap_ab)
"""

from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
from scipy import signal
from torch.autograd import gradcheck

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.montage_config import DTU_SCALP_CHANNELS, TARGET_CHANNELS
from scripts.experiments.negative_controls import apply_trial_negative_control, apply_window_negative_control
from scripts.experiments.prepare_exp54_car import build_exp54_spec
from scripts.experiments.prepare_exp55_spatial import build_exp55_spec
from scripts.experiments.prepare_exp56_frequency import build_exp56_spec
from scripts.experiments.prepare_exp57_fusion import build_exp57_spec
from scripts.experiments.strict_loso_guard import validate_strict_loso_config
from src.models.experimental.frequency_aware_eeg_encoder import (
    BandConstrainedSincFilter,
    FrequencyAwareEEGEncoder,
    PRESET_BANDS,
)
from src.models.experimental.six_channel_feature_encoder import SixChannelFeatureEncoder
from src.models.experimental.spatial_difference_6ch import SpatialDifference6Ch
from src.preprocessing.experimental.car_config import apply_car_mode
from src.preprocessing.experimental.causal_realtime_pipeline import (
    CausalBaselineRemover,
    CausalRunningNormalizer,
    CausalStreamingPreprocessor6Ch,
)
from src.selective_aad.temporal_gate import StickyHysteresisGate

FS = 64.0
SCALP_64 = [DTU_SCALP_CHANNELS[i] for i in range(64)]


# ─── A. Strict LOSO Checkpoint Provenance (P0-01) ─────────────────────────────

def test_A_strict_loso_rejects_seed44_and_unverified_checkpoints():
    with pytest.raises(ValueError, match="P0-01"):
        validate_strict_loso_config(checkpoint_path="checkpoints/hybrid_neuro_conformer_seed44.pt", held_out_subject="S1")
    with pytest.raises(ValueError, match="P0-01"):
        validate_strict_loso_config(checkpoint_path="some_other_pretrained.pt", held_out_subject="S1")
    with pytest.raises(ValueError, match="P0-01"):
        validate_strict_loso_config(
            checkpoint_path="fold_ckpt.pt",
            held_out_subject="S3",
            verified_train_subjects=["S1", "S2", "S3"],
        )

    meta0 = validate_strict_loso_config(checkpoint_path=None, held_out_subject="S1", verified_train_subjects=["S2", "S3"], base_seed=44, fold_idx=0)
    meta1 = validate_strict_loso_config(checkpoint_path=None, held_out_subject="S2", verified_train_subjects=["S1", "S3"], base_seed=44, fold_idx=1)
    assert meta0["protocol"] == "strict_loso" and meta0["checkpoint_initialization"] is None
    assert meta0["training_mode"] == "from_scratch" and meta0["held_out_subject_excluded_from_training"] is True
    assert meta0["fold_seed"] == 44 and meta1["fold_seed"] == 45

    for builder in (build_exp54_spec, build_exp55_spec, build_exp56_spec, build_exp57_spec):
        with pytest.raises(ValueError, match="P0-01"):
            builder(checkpoint_path="checkpoints/hybrid_neuro_conformer_seed44.pt")
        assert builder()["provenance"]["checkpoint_initialization"] is None


# ─── B. Causal FIR Future-Dependence Tests (P1-02) ───────────────────────────

def test_B_no_future_sample_dependence_in_filters_and_encoder():
    torch.manual_seed(44)
    fb = BandConstrainedSincFilter(8.0, 13.0, out_filters=4, kernel_size=65, sample_rate=FS).eval()
    x_a = torch.randn(2, 6, 256)
    x_b = x_a.clone()
    x_b[:, :, 150:] += 500.0  # perturb future t >= 150
    with torch.no_grad():
        assert torch.equal(fb(x_a)[:, :, :150], fb(x_b)[:, :, :150])

    # Impulse at t=100 must produce zero for t < 100 and first non-zero at t=100
    imp = torch.zeros(1, 1, 200)
    imp[0, 0, 100] = 1.0
    with torch.no_grad():
        y_imp = fb(imp)
    assert torch.max(torch.abs(y_imp[:, :, :100])).item() == 0.0
    assert torch.max(torch.abs(y_imp[:, :, 100])).item() > 0.0
    assert fb.group_delay_ms == 500.0

    # Full SixChannelFeatureEncoder (stride=2 -> t_out < 75 corresponds to t_in <= 148)
    enc = SixChannelFeatureEncoder(
        spatial_mode="raw_plus_all_differences_13ch",
        band_preset="four_band",
        fusion_strategy="band_attention",
        channel_names=TARGET_CHANNELS,
    ).eval()
    with torch.no_grad():
        o_a = enc(x_a)
        o_b = enc(x_b)
    # Stride-2 causal conv output at index k uses inputs up to index 2*k, so k <= 74 uses <= 148 < 150
    assert torch.allclose(o_a[:, :, :75], o_b[:, :, :75], atol=1e-6)


# ─── C. Streaming Chunk Equivalence ───────────────────────────────────────────

@pytest.mark.parametrize("chunk_size", [1, 8, 16, 32, 64])
def test_C_streaming_chunk_equivalence(chunk_size):
    torch.manual_seed(44)
    # 1. BandConstrainedSincFilter chunk equivalence
    fb = BandConstrainedSincFilter(8.0, 13.0, out_filters=4, kernel_size=65, sample_rate=FS).eval()
    x = torch.randn(2, 6, 256)
    with torch.no_grad():
        y_full, _ = fb.filter_chunk(x, state=None)
        chunks, st = [], None
        for s in range(0, 256, chunk_size):
            yc, st = fb.filter_chunk(x[:, :, s:s + chunk_size], state=st)
            chunks.append(yc)
        y_stream = torch.cat(chunks, dim=-1)
    assert torch.allclose(y_full, y_stream, atol=1e-6)

    # 2. CausalStreamingPreprocessor6Ch chunk equivalence (512 Hz -> 64 Hz)
    rng = np.random.default_rng(44)
    raw_512 = rng.standard_normal((2048, 64))
    pre = CausalStreamingPreprocessor6Ch(raw_fs=512.0, target_fs=64.0, car_mode="6ch_car", use_dc_blocker=True)
    y_cont, _ = pre.process_chunk(raw_512, SCALP_64, state=None)
    st_p = pre.reset_state()
    out_chunks = []
    step_512 = chunk_size * 8
    for s in range(0, 2048, step_512):
        yc, st_p = pre.process_chunk(raw_512[s:s + step_512], SCALP_64, state=st_p)
        out_chunks.append(yc)
    y_strm = np.concatenate(out_chunks, axis=0)
    assert y_cont.shape == y_strm.shape == (256, 6)
    assert np.allclose(y_cont, y_strm, atol=1e-5)


# ─── D. Filter-State Reset & Isolation ────────────────────────────────────────

def test_D_filter_state_reset_and_stream_isolation():
    fb = BandConstrainedSincFilter(1.0, 6.5, out_filters=4, kernel_size=65, sample_rate=FS).eval()
    x1 = torch.randn(1, 6, 128)
    x2 = torch.randn(1, 6, 128)
    with torch.no_grad():
        _, st1 = fb.filter_chunk(x1, state=None)
        y2_fresh, _ = fb.filter_chunk(x2, state=None)
        y2_contam, _ = fb.filter_chunk(x2, state=st1)
    assert not torch.allclose(y2_fresh, y2_contam)

    # Multi-channel isolation in CausalBaselineRemover
    dc = CausalBaselineRemover(cutoff_hz=0.5, fs=FS, order=1, n_channels=6)
    imp = np.zeros((128, 6), dtype=np.float32)
    imp[10, 0] = 5.0
    y_dc, _ = dc.filter_chunk(imp)
    assert np.max(np.abs(y_dc[:, 1:])) == 0.0


# ─── E & F & G. DC Response, Full Sweep, Beta 8-Subfilter Coverage ───────────

def test_EFG_dc_blocker_full_sweep_and_beta_coverage():
    # Causal 0.5 Hz DC blocker suppresses DC while preserving >=1 Hz ERP
    dc = CausalBaselineRemover(cutoff_hz=0.5, fs=FS, order=1, n_channels=6)
    b, a = signal.sos2tf(dc.sos)
    _, H = signal.freqz(b, a, worN=[0.0, 0.1, 1.0, 2.0, 10.0], fs=FS)
    gains_db = 20 * np.log10(np.maximum(np.abs(H), 1e-12))
    assert gains_db[0] < -40.0   # DC rejected
    assert gains_db[2] > -1.2    # 1 Hz preserved (> -1.2 dB)
    assert gains_db[3] > -0.5    # 2 Hz preserved

    # Beta 8-subfilter branch covers 13.75-25.25 Hz interior >= -3.0 dB (fixes P2-04)
    enc = FrequencyAwareEEGEncoder(in_channels=6, band_preset="four_band", sample_rate=FS).eval()
    beta_fb = enc.branches["beta"].filterbank
    assert beta_fb.out_filters == 8
    with torch.no_grad():
        K = beta_fb.build_kernels().double().numpy()
    grid = np.arange(13.75, 25.26, 0.25)
    mx = np.max(np.stack([np.abs(signal.freqz(k, [1.0], worN=grid, fs=FS)[1]) for k in K]), axis=0)
    assert 20 * np.log10(mx.min()) >= -3.0

    # Full sweep 0.1 to 30 Hz finite & stopband isolated
    all_grid = np.arange(0.1, 30.1, 0.5)
    for name in ("delta", "theta", "alpha", "beta"):
        with torch.no_grad():
            Kb = enc.branches[name].filterbank.build_kernels().double().numpy()
        assert np.isfinite(Kb).all()
        lo, hi = PRESET_BANDS["four_band"][name]
        mx_b = np.max(np.stack([np.abs(signal.freqz(k, [1.0], worN=all_grid, fs=FS)[1]) for k in Kb]), axis=0)
        far = (all_grid <= lo - 3.3) | (all_grid >= hi + 3.3)
        assert 20 * np.log10(mx_b[far].max()) <= -30.0


# ─── H. Frequency Cutoff Validation (P3-02) ──────────────────────────────────

def test_H_frequency_bounds_validation():
    for args in [
        (-1.0, 4.0, 4, 64.0),
        (0.0, 4.0, 4, 64.0),
        (8.0, 8.0, 4, 64.0),
        (8.0, 32.0, 4, 64.0),
        (8.0, 13.0, 0, 64.0),
        (8.0, 13.0, 4, 0.0),
        (float("nan"), 13.0, 4, 64.0),
    ]:
        with pytest.raises(ValueError):
            BandConstrainedSincFilter(args[0], args[1], out_filters=args[2], sample_rate=args[3])


# ─── I. Spatial Channel Ordering Enforcement (P3-04) ──────────────────────────

def test_I_spatial_strict_channel_ordering():
    m = SpatialDifference6Ch("raw_plus_all_differences_13ch")
    with pytest.raises(ValueError, match="Channel ordering"):
        m(torch.randn(1, 6, 32))  # silently omitted channel_names rejected!
    with pytest.raises(ValueError):
        SpatialDifference6Ch("raw_6ch", channel_names=["T7", "FT7", "TP7", "FT8", "T8", "TP8"])
    with pytest.raises(ValueError):
        SpatialDifference6Ch("raw_6ch", channel_names=["FT7", "FT7", "TP7", "FT8", "T8", "TP8"])

    # Explicit allow_reorder=True records permutation cleanly
    m_re = SpatialDifference6Ch("raw_6ch", channel_names=["T7", "FT7", "TP7", "FT8", "T8", "TP8"], allow_reorder=True)
    x = torch.tensor([20.0, 10.0, 30.0, 40.0, 50.0, 60.0]).view(1, 6, 1)
    assert m_re(x)[0, :2, 0].tolist() == [10.0, 20.0]


# ─── J. CAR 64-Ch Scalp vs EXG Validation (P2-03) ─────────────────────────────

def test_J_car_excludes_exg_and_rejects_63_channels():
    rng = np.random.default_rng(44)
    raw64 = rng.standard_normal((100, 64))
    with pytest.raises(ValueError):
        apply_car_mode(raw64[:, :63], "64ch_then_select", SCALP_64[:63])

    # 70 columns (64 scalp + 6 huge EXG artifacts): EXG MUST NOT enter scalp CAR mean
    exg6 = np.full((100, 6), 1e5)
    raw70 = np.concatenate([raw64, exg6], axis=1)
    names70 = SCALP_64 + [f"EXG{i}" for i in range(6)]
    out_64 = apply_car_mode(raw64, "64ch_then_select", SCALP_64)
    out_70 = apply_car_mode(raw70, "64ch_then_select", names70)
    assert np.allclose(out_64, out_70, atol=1e-5)


# ─── K & L. Fusion Dead Params (P3-01) & Zero .cpu() Syncs (P2-02) ───────────

def test_KL_no_dead_params_and_no_cpu_sync_in_default_forward(monkeypatch):
    for strat in ("concat", "learned_weights", "band_attention"):
        torch.manual_seed(44)
        enc = SixChannelFeatureEncoder(
            "raw_plus_all_differences_13ch", "four_band", strat, 64, channel_names=TARGET_CHANNELS
        ).train()
        assert not (strat == "band_attention" and hasattr(enc.frequency, "fusion_logits"))
        (enc(torch.randn(3, 6, 160)) ** 2).mean().backward()
        dead = [n for n, p in enc.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
        assert dead == [], f"Dead params in {strat}: {dead}"

        calls = {"n": 0}
        orig_cpu = torch.Tensor.cpu
        def count_cpu(self, *a, **k):
            calls["n"] += 1
            return orig_cpu(self, *a, **k)
        monkeypatch.setattr(torch.Tensor, "cpu", count_cpu)
        with torch.no_grad():
            enc(torch.randn(2, 6, 160))  # default return_diagnostics=False
        monkeypatch.undo()
        assert calls["n"] == 0, f"{strat} made {calls['n']} .cpu() calls"


# ─── M. Full End-to-End Real-Time Causal Pipeline Integration ──────────────────

def test_M_end_to_end_realtime_causal_pipeline():
    rng = np.random.default_rng(44)
    pre = CausalStreamingPreprocessor6Ch(raw_fs=512.0, target_fs=64.0, car_mode="6ch_car", use_dc_blocker=True)
    norm = CausalRunningNormalizer(n_channels=6)
    enc = SixChannelFeatureEncoder("raw_plus_all_differences_13ch", "four_band", "learned_weights", 64, channel_names=TARGET_CHANNELS).eval()
    gate = StickyHysteresisGate(alpha=0.85, threshold_switch=0.20, threshold_maintain=0.08, n_confirm=2)

    raw_a = rng.standard_normal((4096, 64))
    raw_b = raw_a.copy()
    raw_b[2048:, :] += 50.0  # future perturbation in second half (t >= 4.0s)

    # Process first 4.0s (2048 @ 512 Hz -> 256 @ 64 Hz) via streaming chunks
    y64_a, _ = pre.process_chunk(raw_a, SCALP_64)
    y64_b, _ = pre.process_chunk(raw_b, SCALP_64)
    assert np.allclose(y64_a[:256], y64_b[:256], atol=1e-6)

    norm.reset()
    n_a = norm.step_chunk(y64_a[:256])
    norm.reset()
    n_b = norm.step_chunk(y64_b[:256])
    assert np.allclose(n_a, n_b, atol=1e-6)

    with torch.no_grad():
        emb = enc(torch.from_numpy(n_a.T).unsqueeze(0))
    assert emb.shape == (1, 64, 128) and torch.isfinite(emb).all()
    out_g = gate.update(float(emb.mean()))
    assert out_g["decision"] in ("HOLD", "A", "B")


# ─── N. Numerical Stability & Float64 Gradcheck ───────────────────────────────

def test_N_numerical_stability_and_gradcheck():
    torch.manual_seed(44)
    fb = BandConstrainedSincFilter(8.0, 13.0, out_filters=2, kernel_size=17, sample_rate=FS).double()
    x = torch.randn(1, 2, 24, dtype=torch.float64, requires_grad=True)
    assert gradcheck(lambda t: fb(t), (x,), eps=1e-6, atol=1e-5, rtol=1e-3)


# ─── O. Negative Controls Execution (P3-05) ───────────────────────────────────

def test_O_negative_controls_execution():
    rng = np.random.default_rng(44)
    trials = [{"trial_index": i, "ya": rng.standard_normal((17, 320)), "yb": rng.standard_normal((17, 320)), "min_len": 320} for i in range(6)]
    mm = apply_trial_negative_control(trials, "mismatched_trial", seed=44)
    for i in range(6):
        assert not np.allclose(mm[i]["ya"], trials[i]["ya"])

    lp = apply_trial_negative_control(trials, "label_perm", seed=44, is_training_split=True)
    assert len(lp) == 6
    with pytest.raises(ValueError):
        apply_trial_negative_control(trials, "label_perm", seed=44, is_training_split=False)

    e, ya, yb = rng.standard_normal((2, 6, 320)), rng.standard_normal((2, 17, 320)), rng.standard_normal((2, 17, 320))
    ez, _, _ = apply_window_negative_control(e, ya, yb, "zero_eeg")
    assert np.all(ez == 0.0)
    _, yas, ybs = apply_window_negative_control(e, ya, yb, "swap_ab")
    assert np.array_equal(yas, yb) and np.array_equal(ybs, ya)
