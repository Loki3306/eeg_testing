"""
Stage A (A2-A5 & A7): Six-Channel DTU Smoke Test & Classical Ridge LOSO Baseline.
NO neural network training is run in Stage A.
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import (
    DTU_EEG_ROOT, DTU_AUDIO_ROOT, OUTPUT_ROOT, AUDIO_MAPPING_PATH,
    HIGHPASS_RIDGE_HZ, LOWPASS_RIDGE_HZ, TARGET_FS_HZ,
)
from configs.montage_config import TARGET_CHANNELS, resolve_channel_indices
from configs.experiment_config import StageAConfig
from src.data.dtu_raw_loader import discover_dtu_subjects, load_raw_dtu_subject
from src.data.audio_mapping import load_audio_mapping, index_audio_files, resolve_trial_audio_pair
from src.preprocessing.causal_eeg import CausalEEGPreprocessor, extract_bandpass_causal, zscore_per_trial
from src.audio.gammatone import extract_gammatone_8band, extract_broadband_envelope
from src.evaluation.ridge_baseline import evaluate_loso_ridge
from src.evaluation.metrics import subject_summary_stats


def prepare_montage_dataset(eeg_root: Path, audio_root: Path, mapping_path: Path, target_channels, cfg: StageAConfig, cache_dir: Path, max_subjects=None, skip_car=False):
    eeg_files = discover_dtu_subjects(eeg_root)
    if max_subjects:
        eeg_files = eeg_files[:max_subjects]

    mapping = load_audio_mapping(mapping_path)
    audio_idx = index_audio_files(audio_root)
    preproc = CausalEEGPreprocessor()

    # Cache 8-band Gammatone envelopes by audio filename so 18 subjects share extraction cost
    env_cache_dir = cache_dir / "audio_gammatone_cache"
    env_cache_dir.mkdir(parents=True, exist_ok=True)

    def get_broadband(wav_path: Path) -> np.ndarray:
        npy_p = env_cache_dir / f"{wav_path.stem}_bb64.npy"
        if npy_p.exists():
            return np.load(npy_p)
        g8 = extract_gammatone_8band(wav_path)
        bb = extract_broadband_envelope(g8)
        np.save(npy_p, bb)
        return bb

    subject_trials = {}
    sq_rows = []

    for mp in eeg_files:
        raw = load_raw_dtu_subject(mp)
        scalp_names = [raw.channel_names[i] for i in raw.scalp_indices]
        ch_idx = resolve_channel_indices(scalp_names, target_channels)
        print(f"[PREP] {raw.subject_id}: continuous 512->64 Hz causal preprocessing ({len(target_channels)} ch: {target_channels})...")

        eeg_64_all = preproc.preprocess_continuous_to_64hz(
            raw.eeg_scalp, raw.veog, raw.heog,
            use_car=(cfg.use_car and not skip_car),
            use_eog=cfg.use_eog_regression,
        )

        trials_list = []
        for tr in raw.trials:
            pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, raw.subject_id, tr.trial_index)
            if pa is None or pb is None:
                continue
            s0 = tr.start_sample // 8
            s1 = tr.end_sample // 8
            eeg_tr_raw = eeg_64_all[s0:s1, ch_idx]
            if len(eeg_tr_raw) < int(10 * TARGET_FS_HZ):
                continue

            # Signal quality stats pre-zscore
            if tr.trial_index < 3:
                for ci, cname in enumerate(target_channels):
                    sq_rows.append({
                        "subject": raw.subject_id, "trial": tr.trial_index, "channel": cname,
                        "std_uV": float(np.std(eeg_tr_raw[:, ci])), "p2p_uV": float(np.ptp(eeg_tr_raw[:, ci])),
                    })

            eeg_bp = extract_bandpass_causal(eeg_tr_raw, HIGHPASS_RIDGE_HZ, LOWPASS_RIDGE_HZ, fs=TARGET_FS_HZ)
            eeg_z = zscore_per_trial(eeg_bp, axis=0)

            env_a = get_broadband(pa)
            env_b = get_broadband(pb)
            min_len = min(len(eeg_z), len(env_a), len(env_b))
            trials_list.append({
                "trial_index": tr.trial_index,
                "eeg": eeg_z[:min_len],
                "env_att": zscore_per_trial(env_a[:min_len], axis=0),
                "env_unatt": zscore_per_trial(env_b[:min_len], axis=0),
            })

        if trials_list:
            subject_trials[raw.subject_id] = trials_list

    return subject_trials, pd.DataFrame(sq_rows)


def main():
    parser = argparse.ArgumentParser(description="Stage A: Six-Channel DTU Smoke Test (LOSO Ridge Baseline)")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--max-subjects", type=int, default=None, help="Limit subject count for quick pilot test (min 3 for LOSO)")
    args = parser.parse_args()

    cfg = StageAConfig()
    np.random.seed(cfg.seed)
    out_dir = args.output_root / "stage_a_smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    subject_trials, sq_df = prepare_montage_dataset(
        args.eeg_root, args.audio_root, args.mapping_path,
        TARGET_CHANNELS, cfg, args.output_root, max_subjects=args.max_subjects,
    )
    sq_df.to_csv(out_dir / "signal_quality_6ch.csv", index=False)

    assert len(subject_trials) >= 2, "Need at least 2 subjects for LOSO evaluation."
    res = evaluate_loso_ridge(
        subject_trials, alphas=cfg.ridge_alphas,
        eval_windows_sec=cfg.eval_windows_sec,
        fs_hz=TARGET_FS_HZ, max_lag_samples=16,
    )

    subj_df = pd.DataFrame([{"subject": s, **v} for s, v in res["per_subject"].items()])
    subj_df.to_csv(out_dir / "ridge_6ch_subject_results.csv", index=False)
    pd.DataFrame(res["trial_predictions"]).to_csv(out_dir / "ridge_6ch_trial_predictions.csv", index=False)

    summary = {"target_channels": TARGET_CHANNELS, "n_subjects": len(subj_df), "windows": {}}
    for w_sec in cfg.eval_windows_sec:
        col = f"acc_{w_sec:.0f}s"
        summary["windows"][col] = subject_summary_stats(subj_df[col].tolist())
    summary["windows"]["acc_full_trial"] = subject_summary_stats(subj_df["acc_full_trial"].tolist())

    (out_dir / "ridge_6ch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE A 6-CHANNEL RIDGE LOSO SUMMARY ===")
    for k, v in summary["windows"].items():
        print(f"  {k:15s}: {v['mean_acc']*100:.2f}% +/- {v['std_acc']*100:.2f}% (p vs chance = {v['p_vs_chance']:.4g})")
    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
