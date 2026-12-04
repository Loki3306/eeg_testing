"""
Stage A (A2-A5 & A7): Parallelized Six-Channel DTU Smoke Test & Classical Ridge LOSO Baseline.
Uses all Kaggle CPU cores for Gammatone caching & subject preprocessing + GPU/BLAS Ridge solves.
"""

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import (
    DTU_EEG_ROOT, DTU_AUDIO_ROOT, OUTPUT_ROOT, AUDIO_MAPPING_PATH,
    HIGHPASS_RIDGE_HZ, LOWPASS_RIDGE_HZ, TARGET_FS_HZ, AUDIO_LOWPASS_HZ,
)
from configs.montage_config import TARGET_CHANNELS, resolve_channel_indices
from configs.experiment_config import StageAConfig
from src.data.dtu_raw_loader import discover_dtu_subjects, load_raw_dtu_subject
from src.data.audio_mapping import load_audio_mapping, index_audio_files, resolve_trial_audio_pair
from src.preprocessing.causal_eeg import CausalEEGPreprocessor, extract_bandpass_causal, zscore_per_trial
from src.audio.gammatone import precompute_audio_cache_parallel
from src.evaluation.ridge_baseline import evaluate_loso_ridge
from src.evaluation.metrics import subject_summary_stats


def prepare_multi_montage_datasets(
    eeg_root: Path,
    audio_root: Path,
    mapping_path: Path,
    montage_map: Dict[str, List[str]],
    cfg: StageAConfig,
    cache_dir: Path,
    max_subjects=None,
):
    """
    Loads each DTU .mat ONCE, runs 512->64 Hz causal preprocessing ONCE per subject, and
    slices all requested montages simultaneously (3x faster than loading per montage).
    """
    eeg_files = discover_dtu_subjects(eeg_root)
    if max_subjects:
        eeg_files = eeg_files[:max_subjects]

    mapping = load_audio_mapping(mapping_path)
    audio_idx = index_audio_files(audio_root)

    # 1. Collect all needed WAV paths & batch-extract Gammatone envelopes in parallel
    needed_wavs = set()
    for mp in eeg_files:
        sub_id = mp.stem.upper()
        for t_idx in range(60):
            pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, sub_id, t_idx)
            if pa:
                needed_wavs.add(pa)
            if pb:
                needed_wavs.add(pb)

    print(f"[CACHE] Precomputing/loading 64 Hz Gammatone broadband envelopes for {len(needed_wavs)} unique WAVs...")
    audio_cache = precompute_audio_cache_parallel(
        needed_wavs, cache_dir / "audio_gammatone_cache",
        mode="broadband", audio_lowpass_hz=AUDIO_LOWPASS_HZ, target_fs=int(TARGET_FS_HZ), n_jobs=cfg.n_jobs,
    )

    datasets_by_montage: Dict[str, Dict[str, List[Dict]]] = {m: {} for m in montage_map}
    sq_rows = []

    # 2. Process each subject once (2 workers in parallel to stay well within 30 GB Kaggle RAM)
    def _process_subject(mp: Path):
        raw = load_raw_dtu_subject(mp)
        scalp_names = [raw.channel_names[i] for i in raw.scalp_indices]
        resolved = {m: resolve_channel_indices(scalp_names, chs) for m, chs in montage_map.items()}
        preproc = CausalEEGPreprocessor()
        eeg_64_all = preproc.preprocess_continuous_to_64hz(
            raw.eeg_scalp, raw.veog, raw.heog,
            use_car=cfg.use_car, use_eog=cfg.use_eog_regression,
        )
        # Immediately release 512 Hz arrays to keep RAM low
        del raw.eeg_scalp, raw.veog, raw.heog
        gc.collect()

        sub_out = {m: [] for m in montage_map}
        sub_sq = []
        for tr in raw.trials:
            pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, raw.subject_id, tr.trial_index)
            if pa is None or pb is None:
                continue
            env_a = audio_cache.get(pa.name.lower())
            env_b = audio_cache.get(pb.name.lower())
            if env_a is None or env_b is None:
                continue
            s0, s1 = tr.start_sample // 8, tr.end_sample // 8
            if (s1 - s0) < int(10 * TARGET_FS_HZ):
                continue

            for mname, ch_idx in resolved.items():
                eeg_tr_raw = eeg_64_all[s0:s1, ch_idx]
                if mname == "target_6ch" and tr.trial_index < 3:
                    for ci, cname in enumerate(montage_map[mname]):
                        sub_sq.append({
                            "subject": raw.subject_id, "trial": tr.trial_index, "channel": cname,
                            "std_uV": float(np.std(eeg_tr_raw[:, ci])), "p2p_uV": float(np.ptp(eeg_tr_raw[:, ci])),
                        })
                eeg_bp = extract_bandpass_causal(eeg_tr_raw, HIGHPASS_RIDGE_HZ, LOWPASS_RIDGE_HZ, fs=TARGET_FS_HZ)
                eeg_z = zscore_per_trial(eeg_bp, axis=0)
                ml = min(len(eeg_z), len(env_a), len(env_b))
                sub_out[mname].append({
                    "trial_index": tr.trial_index,
                    "eeg": eeg_z[:ml],
                    "env_att": zscore_per_trial(env_a[:ml], axis=0),
                    "env_unatt": zscore_per_trial(env_b[:ml], axis=0),
                })
        del eeg_64_all
        gc.collect()
        return raw.subject_id, sub_out, sub_sq

    sub_results = Parallel(n_jobs=2, prefer="threads")(delayed(_process_subject)(mp) for mp in eeg_files)
    for sid, sout, ssq in sub_results:
        print(f"  [OK] {sid} processed ({len(next(iter(sout.values())))} trials)")
        for mname, trials_list in sout.items():
            if trials_list:
                datasets_by_montage[mname][sid] = trials_list
        sq_rows.extend(ssq)

    return datasets_by_montage, pd.DataFrame(sq_rows)


def main():
    parser = argparse.ArgumentParser(description="Stage A: Six-Channel DTU Smoke Test (LOSO Ridge Baseline)")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--max-subjects", type=int, default=None)
    args = parser.parse_args()

    cfg = StageAConfig()
    np.random.seed(cfg.seed)
    out_dir = args.output_root / "stage_a_smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets, sq_df = prepare_multi_montage_datasets(
        args.eeg_root, args.audio_root, args.mapping_path,
        {"target_6ch": TARGET_CHANNELS}, cfg, args.output_root, max_subjects=args.max_subjects,
    )
    sq_df.to_csv(out_dir / "signal_quality_6ch.csv", index=False)
    subject_trials = datasets["target_6ch"]

    assert len(subject_trials) >= 2, "Need at least 2 subjects for LOSO evaluation."
    res = evaluate_loso_ridge(
        subject_trials, alphas=cfg.ridge_alphas,
        eval_windows_sec=cfg.eval_windows_sec,
        fs_hz=TARGET_FS_HZ, max_lag_samples=16, n_jobs=cfg.n_jobs,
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


if __name__ == "__main__":
    main()
