"""
Stage B Runner: Train SixChannelNeuroConformer on Kaggle GPU under strict LOSO.
Optimized with parallel 17-ch Gammatone caching, RAM cleanup, FP16 AMP, GPU-resident tensors, and 2x T4 DataParallel.
"""

import argparse
import gc
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import (
    DTU_EEG_ROOT, DTU_AUDIO_ROOT, OUTPUT_ROOT, AUDIO_MAPPING_PATH,
    ERP_BAND_HZ, ALPHA_BAND_HZ, AUDIO_LOWPASS_HZ, TARGET_FS_HZ,
)
from configs.montage_config import TARGET_CHANNELS, resolve_channel_indices
from configs.experiment_config import StageBConfig
from src.data.dtu_raw_loader import discover_dtu_subjects, load_raw_dtu_subject
from src.data.audio_mapping import load_audio_mapping, index_audio_files, resolve_trial_audio_pair
from src.preprocessing.causal_eeg import CausalEEGPreprocessor, extract_bandpass_causal, zscore_per_trial
from src.preprocessing.windowing import slice_overlapping_windows
from src.audio.gammatone import precompute_audio_cache_parallel
from src.training.loso_trainer import train_loso_fold


def main():
    parser = argparse.ArgumentParser(description="Stage B: Train 6-Channel NeuroConformer (LOSO, GPU-Optimized)")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--folds", type=str, default="all", help="Comma-separated test subjects e.g. S1,S2 or 'all'")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    cfg = StageBConfig(epochs=args.epochs, batch_size=args.batch_size)
    out_dir = args.output_root / "stage_b_neuroconformer_6ch"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    eeg_files = discover_dtu_subjects(args.eeg_root)
    mapping = load_audio_mapping(args.mapping_path)
    audio_idx = index_audio_files(args.audio_root)

    needed_wavs = set()
    for mp in eeg_files:
        sub_id = mp.stem.upper()
        for t_idx in range(60):
            pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, sub_id, t_idx)
            if pa:
                needed_wavs.add(pa)
            if pb:
                needed_wavs.add(pb)

    print(f"[CACHE] Parallel precomputation of 17-ch Gammatone+Onset audio for {len(needed_wavs)} WAVs...")
    audio_cache = precompute_audio_cache_parallel(
        needed_wavs, args.output_root / "audio_17ch_cache",
        mode="17ch", audio_lowpass_hz=AUDIO_LOWPASS_HZ, target_fs=int(TARGET_FS_HZ), n_jobs=-1,
    )

    win_smp = int(cfg.window_sec * TARGET_FS_HZ)
    hop_tr = int(cfg.train_hop_sec * TARGET_FS_HZ)
    hop_te = int(cfg.eval_hop_sec * TARGET_FS_HZ)

    def _prep_sub(mp: Path):
        raw = load_raw_dtu_subject(mp)
        scalp_names = [raw.channel_names[i] for i in raw.scalp_indices]
        ch_idx = resolve_channel_indices(scalp_names, TARGET_CHANNELS)
        eeg_64_all = CausalEEGPreprocessor().preprocess_continuous_to_64hz(raw.eeg_scalp, raw.veog, raw.heog)
        del raw.eeg_scalp, raw.veog, raw.heog
        gc.collect()

        tr_x, tr_a, tr_b = [], [], []
        te_x, te_a, te_b = [], [], []
        for tr in raw.trials:
            pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, raw.subject_id, tr.trial_index)
            if pa is None or pb is None:
                continue
            fa, fb = audio_cache.get(pa.name.lower()), audio_cache.get(pb.name.lower())
            if fa is None or fb is None:
                continue
            eeg_64 = eeg_64_all[tr.start_sample // 8: tr.end_sample // 8, ch_idx]
            erp = zscore_per_trial(extract_bandpass_causal(eeg_64, *ERP_BAND_HZ, TARGET_FS_HZ), axis=0)
            alp = zscore_per_trial(extract_bandpass_causal(eeg_64, *ALPHA_BAND_HZ, TARGET_FS_HZ), axis=0)
            eeg_12 = np.concatenate([erp, alp], axis=1).T
            ml = min(eeg_12.shape[1], fa.shape[1], fb.shape[1])
            eeg_12, fa, fb = eeg_12[:, :ml], fa[:, :ml], fb[:, :ml]

            tr_x.extend(slice_overlapping_windows(eeg_12, win_smp, hop_tr))
            tr_a.extend(slice_overlapping_windows(fa, win_smp, hop_tr))
            tr_b.extend(slice_overlapping_windows(fb, win_smp, hop_tr))
            te_x.extend(slice_overlapping_windows(eeg_12, win_smp, hop_te))
            te_a.extend(slice_overlapping_windows(fa, win_smp, hop_te))
            te_b.extend(slice_overlapping_windows(fb, win_smp, hop_te))
        del eeg_64_all
        gc.collect()
        return raw.subject_id, (np.stack(tr_x).astype(np.float32), np.stack(tr_a).astype(np.float32), np.stack(tr_b).astype(np.float32)), (np.stack(te_x).astype(np.float32), np.stack(te_a).astype(np.float32), np.stack(te_b).astype(np.float32))

    prepped = Parallel(n_jobs=2, prefer="threads")(delayed(_prep_sub)(mp) for mp in eeg_files)
    train_windows = {sid: tr for sid, tr, _ in prepped}
    test_windows = {sid: te for sid, _, te in prepped}

    subjects = sorted(train_windows.keys(), key=lambda s: int(s[1:]))
    target_folds = subjects if args.folds.lower() == "all" else [s.strip().upper() for s in args.folds.split(",")]

    results = []
    for fi, te_subj in enumerate(target_folds):
        print(f"\n[STAGE B] LOSO Fold {fi+1}/{len(target_folds)} | Held-Out Test Subject: {te_subj}")
        tr_sub = {s: train_windows[s] for s in subjects if s != te_subj}
        res = train_loso_fold(fi, te_subj, tr_sub, test_windows[te_subj], cfg, ckpt_dir)
        results.append(res)
        print(f"  --> {te_subj}: val_acc={res['val_acc']*100:.2f}%, test_acc={res['test_acc']*100:.2f}% (gpu_resident={res['gpu_resident']})")

    pd.DataFrame(results).to_csv(out_dir / "stage_b_loso_results.csv", index=False)
    (out_dir / "stage_b_summary.json").write_text(json.dumps({"results": results, "mean_test_acc": float(np.mean([r["test_acc"] for r in results]))}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
