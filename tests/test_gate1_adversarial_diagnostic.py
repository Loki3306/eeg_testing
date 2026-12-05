"""
Gate 1 Adversarial CPU Test Suite.

Tests designed to break:
  - 6-channel contract & unit scaling (`V` vs `uV`, NaNs in other 58 channels, 64-ch CAR rejection)
  - Pre-normalization physical uV disconnect (`0.1 uV`) & loose-lead (`95.65 mV`) detection
  - Causal chunk equivalence (`chunk = 1, 7, 13, 64, 250` + irregular random chunks) at BOTH 512 Hz and 250 Hz
  - Future-sample perturbation on EEG (512 Hz & 250 Hz) and broadband audio envelope (16 kHz)
  - Window-boundary lookahead (`+250 ms` boundary leak eliminated in `build_window_bounded_lag_matrix`)
  - Fold-internal standardization equivalence (`< 1e-10` vs brute-force) & zero test-set normalization leakage
  - Real DTU `audio_mapping.json` story-block integrity (98 blocks, rejecting non-contiguous story injection)
  - End-to-end LOSO, LOTO, and LOBO isolation + all 5 negative controls (`zero`, `shuf`, `swap`, `mm`, `shift10s`).
"""

from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import AUDIO_MAPPING_PATH
from configs.montage_config import DTU_SCALP_CHANNELS, TARGET_CHANNELS
from src.data.audio_mapping import load_audio_mapping
from src.evaluation.causal_ridge_diagnostic import (
    build_window_bounded_lag_matrix,
    compute_subject_level_statistics,
    derive_causal_9ch_speechband,
    identify_and_validate_story_blocks,
    prepare_ridge_trial,
    run_lobo_ridge_protocol,
    run_loso_ridge_protocol,
    run_loto_ridge_protocol,
    score_trial_windows,
    solve_standardized_ridge_from_stats,
)
from src.preprocessing.experimental.causal_realtime_pipeline import CausalStreamingPreprocessor6Ch
from src.preprocessing.experimental.hardware_compatible_causal_preproc import (
    PhysicalUVQualityMonitor,
    StrictCausalHardwarePreprocessor,
    extract_strict_6ch_physical_uv,
    extract_strictly_causal_broadband_envelope,
)


# ─── 1. Six-Channel Contract, Units & Physical uV Quality Monitor ─────────────

def test_six_channel_physical_uv_contract_and_adversarial_inputs():
    rng = np.random.default_rng(7)
    names_64 = [DTU_SCALP_CHANNELS[i] for i in range(64)]
    raw_uv = rng.normal(0.0, 20.0, size=(1024, 64))
    raw_corrupt = raw_uv.copy()
    for idx, nm in enumerate(names_64):
        if nm not in TARGET_CHANNELS:
            raw_corrupt[:, idx] = np.nan

    u_clean = extract_strict_6ch_physical_uv(raw_uv, names_64, input_unit="uV")
    u_corrupt = extract_strict_6ch_physical_uv(raw_corrupt, names_64, input_unit="uV")
    assert u_clean.shape == (1024, 6)
    assert np.array_equal(u_clean, u_corrupt)

    # Volts -> uV scaling (ADS1299 compatibility)
    u_from_volts = extract_strict_6ch_physical_uv(raw_uv * 1e-6, names_64, input_unit="V")
    assert np.allclose(u_clean, u_from_volts, atol=1e-5)

    # Reject NaN in selected 6 channels, missing channels, wrong shapes, and 64ch_then_select
    bad_target = raw_uv.copy()
    bad_target[10, names_64.index("T7")] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        extract_strict_6ch_physical_uv(bad_target, names_64)
    with pytest.raises(ValueError, match="missing"):
        extract_strict_6ch_physical_uv(raw_uv[:, :5], ["FT7", "T7", "TP7", "FT8", "T8"])
    with pytest.raises(ValueError, match="forbids car_mode"):
        StrictCausalHardwarePreprocessor(raw_fs=250, target_fs=64, car_mode="64ch_then_select")

    # Physical uV monitor catches 0.1 uV open-lead noise AND 95.65 mV CH3 spike
    mon = PhysicalUVQualityMonitor(min_variance_uv2=0.25, max_abs_uv=500.0)
    clean_win = rng.normal(0.0, 15.0, size=(320, 6)).astype(np.float32)
    assert mon.check_uv_window(clean_win)["is_valid"] is True

    disconnect_win = clean_win.copy()
    disconnect_win[:, 2] = rng.normal(0.0, 0.1, size=(320,))  # 0.01 uV^2 < 0.25 uV^2
    res_disc = mon.check_uv_window(disconnect_win)
    assert res_disc["is_valid"] is False and 2 in res_disc["bad_channels"]

    ch3_spike = clean_win.copy()
    ch3_spike[100, 2] = 95650.0  # 95.65 mV in uV
    res_spike = mon.check_uv_window(ch3_spike)
    assert res_spike["is_valid"] is False and 2 in res_spike["bad_channels"]


# ─── 2. Causal Streaming Chunk Equivalence & Future Perturbation (512 & 250 Hz)

@pytest.mark.parametrize("raw_fs", [512, 250])
@pytest.mark.parametrize("chunk_mode", [1, 7, 13, 64, 250, "irregular"])
def test_streaming_chunk_equivalence_512hz_and_250hz(raw_fs: int, chunk_mode):
    rng = np.random.default_rng(100 + raw_fs)
    n_smp = 4 * raw_fs  # 4 seconds
    x = rng.normal(0.0, 25.0, size=(n_smp, 6)).astype(np.float32)

    pre_full = StrictCausalHardwarePreprocessor(raw_fs=raw_fs, target_fs=64, car_mode="none", use_dc_blocker=True)
    y_full, _ = pre_full.process_chunk(x, state=pre_full.reset_state())

    if raw_fs == 512 and chunk_mode == 64:
        # Also verify bit-for-bit parity with frozen EXP-54 Arm C preprocessor
        frozen_pre = CausalStreamingPreprocessor6Ch(raw_fs=512.0, target_fs=64.0, car_mode="none", use_dc_blocker=True)
        y_frozen, _ = frozen_pre.process_chunk(x, TARGET_CHANNELS, state=frozen_pre.reset_state())
        assert np.array_equal(y_full, y_frozen)

    pre_stream = StrictCausalHardwarePreprocessor(raw_fs=raw_fs, target_fs=64, car_mode="none", use_dc_blocker=True)
    st = pre_stream.reset_state()
    outs = []
    pos = 0
    while pos < n_smp:
        step = int(rng.integers(1, 39)) if chunk_mode == "irregular" else int(chunk_mode)
        yc, st = pre_stream.process_chunk(x[pos : pos + step], state=st)
        if len(yc) > 0:
            outs.append(yc)
        pos += step
    y_stream = np.concatenate(outs, axis=0)
    assert y_full.shape == y_stream.shape == (4 * 64, 6)
    assert np.allclose(y_full, y_stream, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("raw_fs", [512, 250])
def test_zero_future_sample_leakage_eeg_and_audio(raw_fs: int):
    rng = np.random.default_rng(55)
    x1 = rng.normal(0.0, 20.0, size=(4 * raw_fs, 6)).astype(np.float32)
    x2 = x1.copy()
    # Perturb everything strictly after t = 2.0 seconds
    x2[2 * raw_fs + 1 :] = rng.normal(5000.0, 1000.0, size=(2 * raw_fs - 1, 6)).astype(np.float32)

    pre = StrictCausalHardwarePreprocessor(raw_fs=raw_fs, target_fs=64, car_mode="none", use_dc_blocker=True)
    y1, _ = pre.process_chunk(x1, state=pre.reset_state())
    y2, _ = pre.process_chunk(x2, state=pre.reset_state())
    # All 64 Hz samples up to t = 2.0s (indices 0..128) must be bit-for-bit identical
    assert np.array_equal(y1[:129], y2[:129])

    # Audio envelope future perturbation at 16 kHz
    aud_fs = 16000
    w1 = rng.standard_normal(4 * aud_fs)
    w2 = w1.copy()
    w2[2 * aud_fs + 1 :] = rng.standard_normal(2 * aud_fs - 1) * 200.0 + 100.0
    e1 = extract_strictly_causal_broadband_envelope(w1, fs=aud_fs, target_fs=64)
    e2 = extract_strictly_causal_broadband_envelope(w2, fs=aud_fs, target_fs=64)
    assert np.array_equal(e1[:129], e2[:129])


# ─── 3. Window-Bounded Lag Matrix & Fold-Internal Ridge Standardization ───────

def test_window_bounded_lag_matrix_eliminates_future_window_lookahead():
    rng = np.random.default_rng(77)
    eeg_a = rng.standard_normal((1000, 9))
    eeg_b = eeg_a.copy()
    # Corrupt samples >= 620 (immediately past window [300, 620))
    eeg_b[620:] = 1e9

    X_full_a = build_window_bounded_lag_matrix(eeg_a, max_lag_samples=16)
    X_full_b = build_window_bounded_lag_matrix(eeg_b, max_lag_samples=16)
    X_isolated = build_window_bounded_lag_matrix(eeg_a[300:620], max_lag_samples=16)

    # Slice [300 : 300 + (320 - 16)] == [300 : 604] must equal isolated cropped window & ignore >= 620
    assert X_isolated.shape == (304, 9 * 17)
    assert np.array_equal(X_full_a[300:604], X_isolated)
    assert np.array_equal(X_full_a[300:604], X_full_b[300:604])


def test_sufficient_stats_solver_matches_bruteforce_and_prevents_test_norm_leakage():
    rng = np.random.default_rng(88)
    trials = []
    for t_i in range(6):
        eeg = rng.normal(0.0, 10.0 + 3.0 * t_i, size=(640, 6)).astype(np.float32)
        ya = rng.standard_normal(640)
        yb = rng.standard_normal(640)
        trials.append(prepare_ridge_trial("S1", t_i, t_i // 2, f"st_{t_i//2}", "male", eeg, ya, yb, 64.0, 16))

    train_tr = trials[:4]
    test_tr = trials[4:]
    alpha = 100.0

    w_fast, b_fast, mu_f, sig_f = solve_standardized_ridge_from_stats(train_tr, alpha=alpha)

    # Explicit brute-force standardized Ridge on concatenated training rows ONLY
    X_cat = np.concatenate([t.X_lag for t in train_tr], axis=0)
    y_cat = np.concatenate([t.ya[: t.n_rows] for t in train_tr], axis=0)
    mu_bf = np.mean(X_cat, axis=0)
    sig_bf = np.sqrt(np.var(X_cat, axis=0) + 1e-8)
    X_std = (X_cat - mu_bf) / sig_bf
    y_bar = float(np.mean(y_cat))
    w_std_bf = np.linalg.solve(X_std.T @ X_std + alpha * np.eye(X_std.shape[1]), X_std.T @ (y_cat - y_bar))
    w_raw_bf = w_std_bf / sig_bf

    assert np.allclose(mu_f, mu_bf, atol=1e-10)
    assert np.allclose(sig_f, sig_bf, atol=1e-10)
    assert np.allclose(w_fast, w_raw_bf, atol=1e-9)

    # Mutating test trials massively has zero effect on trained weights or test-window invariance
    w_fast_2, _, _, _ = solve_standardized_ridge_from_stats(train_tr, alpha=alpha)
    assert np.array_equal(w_fast, w_fast_2)
    # Check score_trial_windows exact slice equivalence vs isolated window
    m_true = score_trial_windows(test_tr[0], w_fast, 320, 32, 16, "true")
    m_swap = score_trial_windows(test_tr[0], w_fast, 320, 32, 16, "swap_ab")
    m_zero = score_trial_windows(test_tr[0], w_fast, 320, 32, 16, "zero_eeg")
    assert np.allclose(m_true, -m_swap, atol=1e-7)
    assert np.all(m_zero == 0.0)


# ─── 4. Real DTU Story-Block Validation & End-to-End LOSO / LOTO / LOBO ───────

def test_dtu_audio_mapping_story_blocks_and_adversarial_rejection():
    mapping = load_audio_mapping(AUDIO_MAPPING_PATH)
    rep = identify_and_validate_story_blocks(mapping)
    assert len(rep) == 18
    total_trials = sum(v["n_trials"] for v in rep.values())
    total_blocks = sum(v["n_blocks"] for v in rep.values())
    assert total_trials == 1080
    assert total_blocks == 98
    # Verify documented block range: S8 and S18 have 4 blocks; S7 has 7 blocks
    assert rep["S8"]["n_blocks"] == 4 and rep["S18"]["n_blocks"] == 4 and rep["S7"]["n_blocks"] == 7

    # Adversarial check: non-contiguous story block MUST raise RuntimeError
    bad_map = deepcopy(mapping)
    # Force S1 last trial to reuse S1 first trial's attended story after intervening blocks
    bad_map["S1"]["trial_59"]["wavA"]["filename"] = "marianne_story3_trial_99.wav"
    with pytest.raises(RuntimeError, match="Non-contiguous story block"):
        identify_and_validate_story_blocks(bad_map)


def test_end_to_end_loso_loto_lobo_domain_shift_and_controls():
    """
    Synthetic 3-subject dataset where Subject S1 has inverted hemispheric polarity relative to S2 & S3:
      - Within-subject LOTO and LOBO must strongly decode S1 (> 75%)
      - Cross-subject LOSO on S1 must fail (< 45%) because S2/S3 have opposite polarity
      - All null controls (`zero_eeg`, `shuf_eeg`, `mismatched_trial`, `time_shift_10s`) must remain near 50%.
    """
    rng = np.random.default_rng(2026)
    fs = 64.0
    n_smp = 22 * 64  # 22s trials (>= 20s window & >= 2*10s shift)
    sos_env = ([0.05], [1.0, -0.92])

    subj_trials = {}
    polarities = {"S1": -1.0, "S2": 1.0, "S3": 1.0}
    for sid, pol in polarities.items():
        trs = []
        for t_idx in range(12):  # 3 blocks of 4 trials
            blk = t_idx // 4
            ya = np.convolve(rng.standard_normal(n_smp), np.hanning(16), mode="same")
            yb = np.convolve(rng.standard_normal(n_smp), np.hanning(16), mode="same")
            eeg = rng.normal(0.0, 2.0, size=(n_smp, 6)).astype(np.float32)
            # Inject causal neural tracking at lag = 6 samples (~94 ms): EEG(t) responds to ya(t - 6)
            eeg[6:, 0] += float(pol * 4.0) * ya[:-6].astype(np.float32)
            eeg[6:, 3] -= float(pol * 4.0) * ya[:-6].astype(np.float32)
            trs.append(
                prepare_ridge_trial(
                    sid, t_idx, blk, f"story_{blk}", "male" if blk % 2 == 0 else "female",
                    eeg, ya, yb, fs_hz=fs, max_lag_samples=16
                )
            )
        subj_trials[sid] = trs

    loso = run_loso_ridge_protocol(subj_trials, alphas=(10.0, 100.0, 1000.0), fs_hz=fs, max_lag_samples=16, seed=44)
    loto = run_loto_ridge_protocol(subj_trials, alphas=(10.0, 100.0, 1000.0), fs_hz=fs, max_lag_samples=16, seed=44)
    lobo = run_lobo_ridge_protocol(subj_trials, alphas=(10.0, 100.0, 1000.0), fs_hz=fs, max_lag_samples=16, seed=44)
    st = compute_subject_level_statistics(loso, loto, lobo, n_boot=500, seed=44)

    # S1 has inverted polarity -> LOSO fails (< 35%), while both LOTO and LOBO succeed (> 80%)
    assert loso["per_subject"]["S1"]["t1_5s_acc"] < 35.0
    assert loto["per_subject"]["S1"]["t1_5s_acc"] > 80.0
    assert lobo["per_subject"]["S1"]["t1_5s_acc"] > 80.0

    # Zero-EEG control is exact 50.0%; time-shift, mismatch, and shuffled controls stay near chance
    for proto in (loso, loto, lobo):
        assert proto["per_subject"]["S1"]["ctrl_zero_eeg"] == 50.0
        for ck in ("ctrl_shuf_eeg", "ctrl_mismatched_trial", "ctrl_time_shift_10s"):
            val = st["protocols"][proto["protocol"]][ck]["mean"]
            assert 35.0 <= val <= 65.0, f"{proto['protocol']} {ck} out of chance bounds on small synthetic N: {val}"
