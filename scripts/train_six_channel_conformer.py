"""
Stage B Runner: Train SixChannelNeuroConformer on Kaggle GPU under strict LOSO.
NOTE: Do NOT execute Stage B until Stage A smoke-test results are evaluated.
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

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
from src.preprocessing.windowing import slice_overlapping_windows, slice_non_overlapping_windows
from src.audio.gammatone import extract_gammatone_8band, extract_17ch_speech_features
from src.training.loso_trainer import train_loso_fold


def main():
    parser = argparse.ArgumentParser(description="Stage B: Train 6-Channel NeuroConformer (LOSO)")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--folds", type=str, default="all", help="Comma-separated test subjects e.g. S1,S2 or 'all'")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    cfg = StageBConfig(epochs=args.epochs)
    out_dir = args.output_root / "stage_b_neuroconformer_6ch"
    ckpt_dir = out_dir / "checkpoints"
    cache_17 = args.output_root / "audio_17ch_cache"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_17.mkdir(parents=True, exist_ok=True)

    mapping = load_audio_mapping(args.mapping_path)
    audio_idx = index_audio_files(args.audio_root)
    preproc = CausalEEGPreprocessor()

    def get_17ch(wav_path: Path) -> np.ndarray:
        p = cache_17 / f"{wav_path.stem}_17ch.npy"
        if p.exists():
            return np.load(p)
        f17 = extract_17ch_speech_features(extract_gammatone_8band(wav_path), AUDIO_LOWPASS_HZ, TARGET_FS_HZ)
        np.save(p, f17)
        return f17

    win_smp = int(cfg.window_sec * TARGET_FS_HZ)
    hop_tr = int(cfg.train_hop_sec * TARGET_FS_HZ)
    hop_te = int(cfg.eval_hop_sec * TARGET_FS_HZ)

    train_windows, test_windows = {}, {}
    for mp in discover_dtu_subjects(args.eeg_root):
        raw = load_raw_dtu_subject(mp)
        scalp_names = [raw.channel_names[i] for i in raw.scalp_indices]
        ch_idx = resolve_channel_indices(scalp_names, TARGET_CHANNELS)
        eeg_64_all = preproc.preprocess_continuous_to_64hz(raw.eeg_scalp, raw.veog, raw.heog)

        tr_x, tr_a, tr_b = [], [], []
        te_x, te_a, te_b = [], [], []
        for tr in raw.trials:
            pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, raw.subject_id, tr.trial_index)
            if pa is None or pb is None:
                continue
            eeg_64 = eeg_64_all[tr.start_sample // 8: tr.end_sample // 8, ch_idx]
            erp = zscore_per_trial(extract_bandpass_causal(eeg_64, *ERP_BAND_HZ, TARGET_FS_HZ), axis=0)
            alp = zscore_per_trial(extract_bandpass_causal(eeg_64, *ALPHA_BAND_HZ, TARGET_FS_HZ), axis=0)
            eeg_12 = np.concatenate([erp, alp], axis=1).T  # (12, T)
            fa, fb = get_17ch(pa), get_17ch(pb)
            ml = min(eeg_12.shape[1], fa.shape[1], fb.shape[1])
            eeg_12, fa, fb = eeg_12[:, :ml], fa[:, :ml], fb[:, :ml]

            tr_x.extend(slice_overlapping_windows(eeg_12, win_smp, hop_tr))
            tr_a.extend(slice_overlapping_windows(fa, win_smp, hop_tr))
            tr_b.extend(slice_overlapping_windows(fb, win_smp, hop_tr))

            te_x.extend(slice_overlapping_windows(eeg_12, win_smp, hop_te))
            te_a.extend(slice_overlapping_windows(fa, win_smp, hop_te))
            te_b.extend(slice_overlapping_windows(fb, win_smp, hop_te))

        train_windows[raw.subject_id] = (np.stack(tr_x).astype(np.float32), np.stack(tr_a).astype(np.float32), np.stack(tr_b).astype(np.float32))
        test_windows[raw.subject_id] = (np.stack(te_x).astype(np.float32), np.stack(te_a).astype(np.float32), np.stack(te_b).astype(np.float32))

    subjects = sorted(train_windows.keys(), key=lambda s: int(s[1:]))
    target_folds = subjects if args.folds.lower() == "all" else [s.strip().upper() for s in args.folds.split(",")]

    results = []
    for fi, te_subj in enumerate(target_folds):
        print(f"\n[STAGE B] LOSO Fold {fi+1}/{len(target_folds)} | Held-Out Test Subject: {te_subj}")
        tr_sub = {s: train_windows[s] for s in subjects if s != te_subj}
        res = train_loso_fold(fi, te_subj, tr_sub, test_windows[te_subj], cfg, ckpt_dir)
        results.append(res)
        print(f"  --> {te_subj}: val_acc={res['val_acc']*100:.2f}%, test_acc={res['test_acc']*100:.2f}%")

    pd.DataFrame(results).to_csv(out_dir / "stage_b_loso_results.csv", index=False)
    (out_dir / "stage_b_summary.json").write_text(json.dumps({"results": results, "mean_test_acc": float(np.mean([r["test_acc"] for r in results]))}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
