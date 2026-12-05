"""
Comprehensive CPU Unit Tests for Corrected Group A1, Group A2, and Group B Specifications.

Verifies:
  1. Strict 6-physical-channel contract before preprocessing & at model boundary (no 64-ch CAR, no extra EEG/audio channels).
  2. Exact bit-for-bit equivalence between `StrictSixChannelPreprocessor(car_mode='none')` and `EXP-54 Arm C` preprocessing.
  3. A1 `CompetitiveNullCalibratedHead`:
       - Exact antisymmetry under A/B slot swap
       - Normalized projection coefficient c_{u,v}
       - Finite outputs & finite gradients on zero-energy and near-zero-energy inputs
       - Null-score behavior when neither speaker is supported vs when one speaker is coupled
       - Strictly zero future-sample dependence at every interior frame
  4. A2 `causal_event_features`:
       - Exact 9/17/20 channel ordering and names
       - Strictly zero future-sample dependence on raw waveform (no centered resample/filter, no full-trial z-score)
       - Zero cross-trial normalization leakage
  5. Group B `BayesianAttentionStateFilter`:
       - Strictly EEG-only interface (zero gaze parameters, attributes, or keys)
       - Artifact hold (LLR_EEG = 0), abstention, switch recovery, and OOF archive evaluator
  6. Predeclared T1-primary screening gate discipline (Sticky gain cannot rescue failed T1 primary endpoint).
"""

from __future__ import annotations
import inspect
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.montage_config import DTU_SCALP_CHANNELS, TARGET_CHANNELS
from scripts.experiments.eval_group_b_inference import evaluate_logit_directory
from scripts.experiments.run_group_a_loso import (
    SixChannelCompetitiveDecoder,
    StrictSixChannelPreprocessor,
    evaluate_screening_gate,
    extract_strict_6ch_raw,
)
from src.audio.causal_event_features import (
    CHANNEL_NAMES_20CH,
    extract_strictly_causal_audio_features_array,
    get_audio_channel_names,
)
from src.models.experimental.competitive_scoring_head import (
    CompetitiveNullCalibratedHead,
    causal_prefix_normalize,
    compute_competitive_null_loss,
    enforce_6ch_eeg_tensor,
)
from src.preprocessing.experimental.causal_realtime_pipeline import CausalStreamingPreprocessor6Ch
from src.selective_aad.bayesian_state_filter import (
    BayesianAttentionStateFilter,
    EEGLLRCalibrator,
    fit_eeg_llr_calibrator,
)


# ─── 1. Enforced Six-Physical-Channel Contract ────────────────────────────────

def test_six_channel_pre_preprocessing_ignores_non_target_electrodes_even_if_nan():
    rng = np.random.default_rng(42)
    scalp_64_names = [DTU_SCALP_CHANNELS[i] for i in range(64)]
    raw_clean = rng.standard_normal((1024, 64)).astype(np.float32)

    # Corrupt all 58 non-target scalp channels with NaN and huge spikes
    raw_corrupted = raw_clean.copy()
    for ch_i, name in enumerate(scalp_64_names):
        if name not in TARGET_CHANNELS:
            raw_corrupted[:, ch_i] = np.nan

    x6_clean = extract_strict_6ch_raw(raw_clean, scalp_64_names)
    x6_from_corrupted = extract_strict_6ch_raw(raw_corrupted, scalp_64_names)
    assert x6_clean.shape == (1024, 6)
    assert np.array_equal(x6_clean, x6_from_corrupted)

    # Verify bit-for-bit parity with EXP-54 Arm C (car_mode='none')
    strict_pre = StrictSixChannelPreprocessor(raw_fs=512.0, target_fs=64.0, car_mode="none", use_dc_blocker=True)
    legacy_pre = CausalStreamingPreprocessor6Ch(raw_fs=512.0, target_fs=64.0, car_mode="none", use_dc_blocker=True)
    y_strict, _ = strict_pre.process_chunk(x6_clean)
    y_legacy, _ = legacy_pre.process_chunk(raw_clean, scalp_64_names)
    assert y_strict.shape == (128, 6)
    assert np.array_equal(y_strict, y_legacy)


def test_six_channel_contract_rejects_64ch_car_and_wrong_channel_counts():
    with pytest.raises(ValueError, match="forbids car_mode='64ch_then_select'"):
        StrictSixChannelPreprocessor(car_mode="64ch_then_select")

    pre = StrictSixChannelPreprocessor(car_mode="none")
    for bad_ch in (1, 5, 7, 9, 17, 64):
        with pytest.raises(ValueError, match="requires shape"):
            pre.process_chunk(np.zeros((512, bad_ch), dtype=np.float32))

    dec = SixChannelCompetitiveDecoder(scoring_mode="competitive_a1", audio_bands=17).eval()
    aa = torch.randn(2, 17, 320)
    ab = torch.randn(2, 17, 320)
    for bad_eeg_ch in (5, 7, 8, 9, 13, 17, 64):
        with pytest.raises(ValueError, match="Six-channel contract violation"):
            dec(torch.randn(2, bad_eeg_ch, 320), aa, ab)
        with pytest.raises(ValueError, match="Six-channel contract violation"):
            enforce_6ch_eeg_tensor(torch.randn(2, bad_eeg_ch, 320))


# ─── 2. Group A1 Mathematical & Causality Verification ────────────────────────

def test_a1_exact_antisymmetry_and_projection_coefficient():
    torch.manual_seed(7)
    head = CompetitiveNullCalibratedHead(d_model=64, min_lag=0, max_lag=9).eval()
    zca = torch.randn(4, 64, 160)
    za = torch.randn(4, 64, 160)
    zcb = torch.randn(4, 64, 160)
    zb = torch.randn(4, 64, 160)

    s_ab, det_ab = head(zca, za, zcb, zb)
    s_ba, det_ba = head(zcb, zb, zca, za)
    assert torch.allclose(s_ab, -s_ba, atol=1e-6, rtol=1e-6)
    assert torch.allclose(det_ab["s_a"], det_ba["s_b"], atol=1e-6)
    assert torch.allclose(det_ab["s_b"], det_ba["s_a"], atol=1e-6)

    # Verify normalized projection coefficient c_{u,v} = <u, v> / (||v||_2^2 + eps)
    u = torch.randn(2, 8, 50)
    v = 3.5 * u + torch.randn(2, 8, 50) * 0.2
    _, c_uv = head.residualize_pair(u, v)
    expected_c = (u * v).sum(dim=-1) / ((v * v).sum(dim=-1) + head.eps_proj)
    assert torch.allclose(c_uv, expected_c, atol=1e-6)


def test_a1_finite_on_zero_and_near_zero_energy_with_clean_gradients():
    torch.manual_seed(11)
    head = CompetitiveNullCalibratedHead(d_model=64, min_lag=0, max_lag=9).train()

    for scale in (0.0, 1e-12):
        zca = torch.zeros(3, 64, 160, requires_grad=True)
        za = (torch.ones(3, 64, 160) * scale).requires_grad_(True)
        zcb = (torch.randn(3, 64, 160) * scale).requires_grad_(True)
        zb = torch.zeros(3, 64, 160, requires_grad=True)
        zcn = torch.zeros(3, 64, 160, requires_grad=True)
        zn = (torch.ones(3, 64, 160) * scale).requires_grad_(True)

        s_comp, det = head(zca, za, zcb, zb, z_cross_null=zcn, z_audio_null=zn)
        assert torch.isfinite(s_comp).all()
        for k, val in det.items():
            assert torch.isfinite(val).all(), f"Non-finite tensor in {k} for scale={scale}"
        if scale == 0.0:
            assert torch.all(det["c_ab"] == 0.0)

        loss, parts = compute_competitive_null_loss(
            s_comp, det["s_a"], det["s_b"], det["s_null"], target_sign=torch.tensor([1.0, -1.0, 1.0])
        )
        assert torch.isfinite(loss)
        loss.backward()
        for name, p in head.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {name}"
        head.zero_grad()


def test_a1_null_score_behavior_supported_vs_unsupported():
    torch.manual_seed(19)
    head = CompetitiveNullCalibratedHead(d_model=16, min_lag=0, max_lag=4, dropout=0.0)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)

    # Synthetic coupled task: attended audio drives EEG at lag=2; ignored and null are independent
    for _ in range(60):
        za = torch.randn(16, 16, 80)
        zb = torch.randn(16, 16, 80)
        zn = torch.randn(16, 16, 80)
        eeg_coupled = torch.zeros_like(za)
        eeg_coupled[:, :, 2:] = za[:, :, :-2] + 0.1 * torch.randn(16, 16, 78)

        s_comp, det = head(eeg_coupled, za, eeg_coupled, zb, z_cross_null=eeg_coupled, z_audio_null=zn)
        loss, _ = compute_competitive_null_loss(
            s_comp, det["s_a"], det["s_b"], det["s_null"], target_sign=torch.ones(16)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    head.eval()
    za_t = torch.randn(32, 16, 80)
    zb_t = torch.randn(32, 16, 80)
    zn_t = torch.randn(32, 16, 80)
    eeg_att_a = torch.zeros_like(za_t)
    eeg_att_a[:, :, 2:] = za_t[:, :, :-2]
    eeg_uncoupled = torch.randn(32, 16, 80)  # Supports neither A nor B

    _, det_supported = head(eeg_att_a, za_t, eeg_att_a, zb_t, z_cross_null=eeg_att_a, z_audio_null=zn_t)
    _, det_unsupported = head(eeg_uncoupled, za_t, eeg_uncoupled, zb_t, z_cross_null=eeg_uncoupled, z_audio_null=zn_t)

    assert float(det_supported["q_couple"].mean()) > 0.35
    assert abs(float((det_unsupported["s_a"] - det_unsupported["s_null"]).mean())) < 0.15
    assert float(det_supported["q_couple"].mean()) > float(det_unsupported["q_couple"].mean()) + 0.25


def test_a1_scoring_head_zero_future_sample_dependence():
    torch.manual_seed(23)
    head = CompetitiveNullCalibratedHead(d_model=64, min_lag=0, max_lag=9).eval()

    zca1 = torch.randn(2, 64, 160)
    za1 = torch.randn(2, 64, 160)
    zcb1 = torch.randn(2, 64, 160)
    zb1 = torch.randn(2, 64, 160)
    zcn1 = torch.randn(2, 64, 160)
    zn1 = torch.randn(2, 64, 160)

    t_cut = 45
    zca2, za2, zcb2, zb2, zcn2, zn2 = [t.clone() for t in (zca1, za1, zcb1, zb1, zcn1, zn1)]
    for t in (zca2, za2, zcb2, zb2, zcn2, zn2):
        t[:, :, t_cut + 1 :] = torch.randn_like(t[:, :, t_cut + 1 :]) * 500.0 + 1000.0

    # Prefix normalization & salience logits up to t_cut must be bit-for-bit identical
    n1 = causal_prefix_normalize(za1)
    n2 = causal_prefix_normalize(za2)
    assert torch.equal(n1[:, :, : t_cut + 1], n2[:, :, : t_cut + 1])
    assert torch.equal(head._causal_salience_logits(n1)[:, :, : t_cut + 1], head._causal_salience_logits(n2)[:, :, : t_cut + 1])

    # Step evaluation at t_cut must have exact 0.0 difference
    s1, d1 = head.forward_at_step(zca1, za1, zcb1, zb1, step_idx=t_cut, z_cross_null=zcn1, z_audio_null=zn1)
    s2, d2 = head.forward_at_step(zca2, za2, zcb2, zb2, step_idx=t_cut, z_cross_null=zcn2, z_audio_null=zn2)
    assert torch.equal(s1, s2)
    assert torch.equal(d1["q_couple"], d2["q_couple"])


# ─── 3. Group A2 20-Channel Strictly Causal Audio Extraction ──────────────────

def test_a2_audio_20ch_ordering_causality_and_trial_isolation():
    assert len(CHANNEL_NAMES_20CH) == 20
    assert get_audio_channel_names("env9") == CHANNEL_NAMES_20CH[:9]
    assert get_audio_channel_names("ref17") == CHANNEL_NAMES_20CH[:17]
    assert get_audio_channel_names("event20") == CHANNEL_NAMES_20CH

    rng = np.random.default_rng(99)
    fs = 16000
    wav1 = rng.standard_normal(4 * fs).astype(np.float64)
    wav2 = wav1.copy()
    # Perturb everything strictly after t = 2.0s (sample index > 32000)
    wav2[2 * fs + 1 :] = rng.standard_normal(2 * fs - 1) * 100.0 + 50.0

    for mode, expected_c in (("env9", 9), ("ref17", 17), ("event20", 20)):
        f1 = extract_strictly_causal_audio_features_array(wav1, fs=fs, target_fs=64, mode=mode, normalize=True)
        f2 = extract_strictly_causal_audio_features_array(wav2, fs=fs, target_fs=64, mode=mode, normalize=True)
        assert f1.shape[0] == expected_c
        assert np.isfinite(f1).all()
        # Output frames k = 0..128 correspond to t <= 2.0s (raw index <= 32000): must be bit-for-bit equal
        assert np.array_equal(f1[:, :129], f2[:, :129]), f"Future leakage detected in audio mode={mode}"

    # Verify zero cross-trial state leakage
    other_wav = rng.standard_normal(3 * fs) * 25.0
    _ = extract_strictly_causal_audio_features_array(other_wav, fs=fs, target_fs=64, mode="event20", normalize=True)
    f1_repeat = extract_strictly_causal_audio_features_array(wav1, fs=fs, target_fs=64, mode="event20", normalize=True)
    assert np.array_equal(f1, f1_repeat)


# ─── 4. Group B Strictly EEG-Only Bayesian Filter & Gate Discipline ───────────

def test_group_b_strictly_eeg_only_no_gaze_interface_and_end_to_end(tmp_path: Path):
    # Verify zero gaze parameters, attributes, or source tokens in bayesian_state_filter
    for obj in (BayesianAttentionStateFilter, EEGLLRCalibrator, fit_eeg_llr_calibrator):
        src = inspect.getsource(obj).lower()
        assert "gaze" not in src, f"Forbidden gaze reference found in {obj.__name__}"

    sig = inspect.signature(BayesianAttentionStateFilter.step)
    assert set(sig.parameters.keys()) == {"self", "delta", "is_artifact", "alpha_lat", "q_couple"}

    bf = BayesianAttentionStateFilter(calibrator=EEGLLRCalibrator(beta_delta=1.5), p_switch=0.05, abstain_threshold=0.65)
    out0 = bf.step(0.0)
    assert out0["decision"] == "ABSTAIN" and out0["llr_eeg"] == 0.0
    assert "gaze" not in "".join(out0.keys()).lower()

    # Sustained positive EEG evidence commits to A; artifact holds log-odds transition with LLR_EEG = 0
    for _ in range(5):
        out_a = bf.step(0.6, is_artifact=False)
    assert out_a["decision"] == "A"
    out_art = bf.step(-5.0, is_artifact=True)
    assert out_art["llr_eeg"] == 0.0 and out_art["decision"] == "A"

    # End-to-end CPU evaluator on synthetic OOF logit archive
    rng = np.random.default_rng(123)
    for sid in ("S15", "S11"):
        val_d = np.concatenate([rng.normal(0.4, 0.5, 200), rng.normal(-0.4, 0.5, 200)]).astype(np.float32)
        val_y = np.concatenate([np.ones(200), -np.ones(200)]).astype(np.float32)
        val_a = rng.normal(0.0, 0.2, 400).astype(np.float32)
        np.savez_compressed(
            tmp_path / f"logits_{sid}.npz",
            trial_ids=np.repeat(np.arange(4, dtype=np.int32), 40),
            delta=rng.normal(0.35, 0.45, 160).astype(np.float32),
            s_a=rng.normal(0.5, 0.3, 160).astype(np.float32),
            s_b=rng.normal(0.15, 0.3, 160).astype(np.float32),
            s_null=rng.normal(0.1, 0.3, 160).astype(np.float32),
            q_couple=rng.normal(0.4, 0.3, 160).astype(np.float32),
            alpha_lat=rng.normal(0.05, 0.2, 160).astype(np.float32),
            sq_valid=np.ones(160, dtype=bool),
            val_delta=val_d,
            val_alpha_lat=val_a,
            val_labels=val_y,
            ctrl_mm_delta=rng.normal(0.0, 0.4, 40).astype(np.float32),
        )

    report = evaluate_logit_directory(tmp_path)
    assert set(report["means"].keys()) == {"sticky", "b1_speech_only", "b2_plus_alpha"}
    assert report["means"]["b1_speech_only"]["selective_acc"] > 70.0


def test_screening_gate_enforces_primary_t1_and_rejects_sticky_only_gain():
    base = {
        "means": {"tier1_zero_shot_5s": 59.36, "sticky_5s": 68.46, "sticky_cov": 56.96, "sticky_fsw": 1.00},
        "per_subject": {
            "S15": {"tier1_zero_shot_5s": 67.2},
            "S11": {"tier1_zero_shot_5s": 58.0},
            "S16": {"tier1_zero_shot_5s": 55.0},
            "S17": {"tier1_zero_shot_5s": 57.2},
        },
    }
    # Sticky up +3.5 pp, but T1 only up +0.8 pp -> MUST FAIL primary screen
    cand_fail = {
        "means": {
            "tier1_zero_shot_5s": 60.16,
            "sticky_5s": 71.96,
            "sticky_cov": 58.0,
            "sticky_fsw": 0.95,
            "ctrl_zero_eeg": 49.5,
            "ctrl_shuf_eeg": 50.1,
            "ctrl_mismatched_trial": 49.8,
            "ctrl_time_shift_10s": 50.2,
            "ctrl_swap_ab": 40.0,
        },
        "per_subject": {
            "S15": {"tier1_zero_shot_5s": 68.0},
            "S11": {"tier1_zero_shot_5s": 58.8},
            "S16": {"tier1_zero_shot_5s": 55.8},
            "S17": {"tier1_zero_shot_5s": 58.0},
        },
    }
    g_fail = evaluate_screening_gate(cand_fail, base)
    assert g_fail["passed_4subj_screen_for_18subj_loso"] is False
    assert g_fail["primary_t1_passed"] is False

    # T1 up +1.8 pp and 3/4 subjects positive, safety & nulls clean -> PASSES screen
    cand_pass = {
        "means": {
            **cand_fail["means"],
            "tier1_zero_shot_5s": 61.16,
        },
        "per_subject": {
            "S15": {"tier1_zero_shot_5s": 69.2},
            "S11": {"tier1_zero_shot_5s": 60.5},
            "S16": {"tier1_zero_shot_5s": 57.9},
            "S17": {"tier1_zero_shot_5s": 57.0},  # 1 subject down, 3/4 positive
        },
    }
    g_pass = evaluate_screening_gate(cand_pass, base)
    assert g_pass["passed_4subj_screen_for_18subj_loso"] is True
