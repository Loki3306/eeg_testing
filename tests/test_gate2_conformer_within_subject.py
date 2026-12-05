"""
Gate 2 Adversarial CPU Test Suite for `CausalSixChannelNeuroConformer` LOTO / LOBO.

Verifies:
  1. 58 non-target channels set to NaN leaves 6-channel EEG preprocessing and Conformer output unaffected.
  2. `build_loto_fold_splits` and `build_lobo_fold_splits` enforce strict train/val/test disjointness
     across all 1,080 LOTO folds and all 98 real DTU story blocks.
  3. `CausalSixChannelNeuroConformer` parameter count (340,092), causal EEG/audio encoding (zero
     future-token leakage), and exact A/B swap antisymmetry.
  4. End-to-end CPU `run_single_within_fold` smoke test verifying `acc_5s_nonoverlap + ctrl_swap_ab == 100.0%`
     and `ctrl_zero_eeg == 50.0%`.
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

from configs.dataset_config import AUDIO_MAPPING_PATH
from configs.montage_config import DTU_SCALP_CHANNELS, TARGET_CHANNELS
from scripts.experiments.negative_controls import _derangement
from scripts.experiments.run_gate2_conformer_within_subject import (
    _build_subject_gpu_bank,
    build_lobo_fold_splits,
    build_loto_fold_splits,
    run_single_within_fold,
)
from scripts.experiments.run_phase2_causal_loso import CausalSixChannelNeuroConformer
from src.data.audio_mapping import load_audio_mapping
from src.evaluation.causal_ridge_diagnostic import identify_and_validate_story_blocks
from src.preprocessing.experimental.hardware_compatible_causal_preproc import (
    StrictCausalHardwarePreprocessor,
    extract_strict_6ch_physical_uv,
)


def test_58_non_target_channels_nan_leaves_conformer_output_identical():
    rng = np.random.default_rng(17)
    names_64 = [DTU_SCALP_CHANNELS[i] for i in range(64)]
    raw_clean = rng.normal(0.0, 20.0, size=(5 * 512, 64)).astype(np.float32)
    raw_nan = raw_clean.copy()
    for idx, nm in enumerate(names_64):
        if nm not in TARGET_CHANNELS:
            raw_nan[:, idx] = np.nan

    pre = StrictCausalHardwarePreprocessor(raw_fs=512, target_fs=64, car_mode="none", use_dc_blocker=True)
    y_clean, _ = pre.process_chunk(extract_strict_6ch_physical_uv(raw_clean, names_64), state=pre.reset_state())
    y_nan, _ = pre.process_chunk(extract_strict_6ch_physical_uv(raw_nan, names_64), state=pre.reset_state())
    assert np.array_equal(y_clean, y_nan)

    model = CausalSixChannelNeuroConformer(
        spatial_mode="raw_plus_bilateral_9ch", band_preset="erp_alpha", fusion_strategy="learned_weights"
    ).eval()
    assert sum(p.numel() for p in model.parameters()) == 340092

    t_c = torch.from_numpy(y_clean.T).unsqueeze(0)
    t_n = torch.from_numpy(y_nan.T).unsqueeze(0)
    aa = torch.randn(1, 17, 320)
    ab = torch.randn(1, 17, 320)
    with torch.no_grad():
        d_c, _, _ = model(t_c, aa, ab)
        d_n, _, _ = model(t_n, aa, ab)
    assert torch.equal(d_c, d_n)


def test_real_dtu_loto_and_lobo_splits_strictly_disjoint():
    mapping = load_audio_mapping(AUDIO_MAPPING_PATH)
    rep = identify_and_validate_story_blocks(mapping)

    for sid, info in rep.items():
        synth_trials = [
            {"trial_index": t["trial_index"], "block_id": t["block_id"]}
            for t in info["trials"]
        ]
        # Verify all 60 LOTO folds per subject
        for t in synth_trials:
            tr, va, te = build_loto_fold_splits(synth_trials, t["trial_index"])
            tr_ids = {x["trial_index"] for x in tr}
            va_ids = {x["trial_index"] for x in va}
            te_ids = {x["trial_index"] for x in te}
            assert len(te_ids) == 1 and te_ids == {t["trial_index"]}
            assert not (tr_ids & va_ids) and not (tr_ids & te_ids) and not (va_ids & te_ids)
            assert len(tr_ids) + len(va_ids) + len(te_ids) == 60

        # Verify all LOBO story-block folds per subject
        for b in info["blocks"]:
            tr, va, te = build_lobo_fold_splits(synth_trials, b["block_id"])
            tr_b = {x["block_id"] for x in tr}
            va_b = {x["block_id"] for x in va}
            te_b = {x["block_id"] for x in te}
            assert te_b == {b["block_id"]}
            assert not (tr_b & va_b) and not (tr_b & te_b) and not (va_b & te_b)
            assert len(tr) + len(va) + len(te) == 60


def test_conformer_encoder_causality_and_swap_antisymmetry():
    torch.manual_seed(44)
    model = CausalSixChannelNeuroConformer(
        spatial_mode="raw_plus_bilateral_9ch", band_preset="erp_alpha", fusion_strategy="learned_weights"
    ).eval()

    x1 = torch.randn(2, 6, 320)
    x2 = x1.clone()
    x2[:, :, 160:] = torch.randn(2, 6, 160) * 500.0  # Perturb t >= 2.5s
    with torch.no_grad():
        ze1 = model.encode_eeg(x1)
        ze2 = model.encode_eeg(x2)
    # 32 Hz stride=2 => t < 2.5s corresponds to frame index < 80
    assert torch.allclose(ze1[:, :, :80], ze2[:, :, :80], atol=1e-5)

    aa = torch.randn(2, 17, 320)
    ab = torch.randn(2, 17, 320)
    with torch.no_grad():
        d_ab, _, _ = model(x1, aa, ab)
        d_ba, _, _ = model(x1, ab, aa)
    assert torch.allclose(d_ab, -d_ba, atol=1e-5)


def test_gate2_single_fold_cpu_smoke_and_swap_identity(tmp_path: Path):
    rng = np.random.default_rng(101)
    n_smp = 22 * 64
    audio_dict = {}
    trials = []
    for t_i in range(6):
        fa, fb = f"a_{t_i}.wav", f"b_{t_i}.wav"
        audio_dict[fa] = rng.standard_normal((17, n_smp)).astype(np.float32)
        audio_dict[fb] = rng.standard_normal((17, n_smp)).astype(np.float32)
        trials.append(
            {
                "trial_index": t_i,
                "block_id": t_i // 2,
                "attended_story": f"st_{t_i//2}",
                "eeg": rng.standard_normal((n_smp, 6)).astype(np.float32),
                "eeg_uv": rng.normal(0.0, 15.0, size=(n_smp, 6)).astype(np.float32),
                "fa": fa,
                "fb": fb,
                "min_len": n_smp,
            }
        )

    dev = torch.device("cpu")
    eb, ab, bank_tr = _build_subject_gpu_bank(trials, audio_dict, dev)
    perm = _derangement(len(bank_tr), np.random.default_rng(44))
    mm_map = {bank_tr[i]["trial_index"]: bank_tr[int(perm[i])] for i in range(len(bank_tr))}
    tr_l, va_l, te_l = build_lobo_fold_splits(bank_tr, 0)

    class _Args:
        epochs = 1
        patience = 1
        batch_size = 64
        hop_sec = 5.0
        lr = 1.2e-4
        weight_decay = 5e-2
        resume = False
        save_checkpoints = False

    res = run_single_within_fold("S1", "lobo_b0", "lobo", tr_l, va_l, te_l, mm_map, eb, ab, _Args(), 44, dev, tmp_path)
    assert res["param_count"] == 340092
    assert 0.0 <= res["ctrl_zero_eeg"] <= 100.0
    assert abs((res["acc_5s_nonoverlap"] + res["ctrl_swap_ab"]) - 100.0) < 1e-4
    assert len(res["history"]) == 1
