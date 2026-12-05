"""
Phase 3 Reproduction Runner for NeuroConformer-v4 + SpatialEEGAdapter + StickyHysteresisGate.

Bridges eeg_testing's verified raw DTU .mat + audio_mapping.json + 8-band Gammatone cache
to the verbatim ISEF_Project NeuroConformer-v4 training & 4-tier evaluation pipeline.

Supports:
- Stage 3A: --eval-only --checkpoint-path /path/to/hybrid_neuro_conformer_seed44.pt
- Stage 3B: From-scratch seed=44 on original 80/20 split (--split-mode original_80_20)
- Stage 3C: 18-fold Leave-One-Subject-Out (--split-mode loso)
"""

from __future__ import annotations
import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import DTU_EEG_ROOT, DTU_AUDIO_ROOT, OUTPUT_ROOT, AUDIO_MAPPING_PATH, TARGET_FS_HZ
from configs.montage_config import REFERENCE_8CH_EXPANDED, resolve_channel_indices
from src.data.dtu_raw_loader import discover_dtu_subjects, load_raw_dtu_subject
from src.data.audio_mapping import load_audio_mapping, index_audio_files, resolve_trial_audio_pair
from src.audio.gammatone import extract_or_load_gammatone_cache
from src.preprocessing.causal_eeg import CausalEEGPreprocessor
from src.streaming.causal_filters import DualBandCausalEEGFilter
from src.training.neuroconformer_pipeline import FS, butter_lowpass_sosfilt, train_and_evaluate_split


def prepare_subject_trials(
    mp: Path,
    mapping: Dict,
    audio_idx: Dict[str, Path],
    gammatone_cache: Dict[str, np.ndarray],
    args,
) -> Tuple[str, List[Dict]]:
    raw = load_raw_dtu_subject(mp)
    scalp_names = [raw.channel_names[i] for i in raw.scalp_indices]
    ch_idx = resolve_channel_indices(scalp_names, REFERENCE_8CH_EXPANDED)
    eeg64 = CausalEEGPreprocessor().preprocess_continuous_to_64hz(
        raw.eeg_scalp, raw.veog, raw.heog, use_car=True, use_eog=True, zero_phase=True
    )
    del raw.eeg_scalp, raw.veog, raw.heog
    gc.collect()

    causal_eeg_filter = DualBandCausalEEGFilter(
        erp_lowcut=args.eeg_lowcut,
        erp_highcut=args.eeg_highcut,
        alpha_lowcut=args.alpha_lowcut,
        alpha_highcut=args.alpha_highcut,
        fs=TARGET_FS_HZ,
        order=2,
        n_channels=len(ch_idx),
    )

    trials_out = []
    for tr in raw.trials:
        pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, raw.subject_id, tr.trial_index)
        if pa is None or pb is None:
            continue
        fa, fb = pa.name.lower(), pb.name.lower()
        if fa not in gammatone_cache or fb not in gammatone_cache:
            continue
        s0, s1 = tr.start_sample // 8, tr.end_sample // 8
        raw_eeg = eeg64[s0:s1, ch_idx].astype(np.float32)
        cur_ya = gammatone_cache[fa].astype(np.float32)  # (8, T)
        cur_yb = gammatone_cache[fb].astype(np.float32)
        min_len = min(len(raw_eeg), cur_ya.shape[-1], cur_yb.shape[-1])
        if min_len < int(args.window_sec * FS):
            continue
        raw_eeg = raw_eeg[:min_len]
        cur_ya = cur_ya[:, :min_len]
        cur_yb = cur_yb[:, :min_len]

        causal_eeg_filter.reset()
        eeg_erp, eeg_alpha = causal_eeg_filter.process_chunk(raw_eeg)
        eeg_erp = (eeg_erp - np.mean(eeg_erp, axis=0, keepdims=True)) / (np.std(eeg_erp, axis=0, keepdims=True) + 1e-12)
        eeg_alpha = (eeg_alpha - np.mean(eeg_alpha, axis=0, keepdims=True)) / (np.std(eeg_alpha, axis=0, keepdims=True) + 1e-12)
        eeg_c = np.concatenate([eeg_erp, eeg_alpha], axis=-1)  # (T, 16)

        ya_c = butter_lowpass_sosfilt(cur_ya, args.audio_lowpass, FS, order=2).astype(np.float32)
        yb_c = butter_lowpass_sosfilt(cur_yb, args.audio_lowpass, FS, order=2).astype(np.float32)
        ya_c = (ya_c - np.mean(ya_c, axis=-1, keepdims=True)) / (np.std(ya_c, axis=-1, keepdims=True) + 1e-12)
        yb_c = (yb_c - np.mean(yb_c, axis=-1, keepdims=True)) / (np.std(yb_c, axis=-1, keepdims=True) + 1e-12)

        if args.include_onsets:
            oa = np.maximum(0.0, np.diff(ya_c, prepend=ya_c[:, :1], axis=-1))
            ob = np.maximum(0.0, np.diff(yb_c, prepend=yb_c[:, :1], axis=-1))
            oa = (oa - np.mean(oa, axis=-1, keepdims=True)) / (np.std(oa, axis=-1, keepdims=True) + 1e-12)
            ob = (ob - np.mean(ob, axis=-1, keepdims=True)) / (np.std(ob, axis=-1, keepdims=True) + 1e-12)
            ya_c = np.concatenate([ya_c, oa], axis=0)
            yb_c = np.concatenate([yb_c, ob], axis=0)

        if args.include_broadband:
            bba = np.mean(ya_c[:8], axis=0, keepdims=True)
            bbb = np.mean(yb_c[:8], axis=0, keepdims=True)
            ya_c = np.concatenate([bba, ya_c], axis=0)
            yb_c = np.concatenate([bbb, yb_c], axis=0)

        trial_dir = 1.0 if tr.trigger_start == 1 else 0.0
        trials_out.append({
            "trial_index": tr.trial_index,
            "eeg": eeg_c,   # (T, 16)
            "ya": ya_c,     # (17, T)
            "yb": yb_c,     # (17, T)
            "dir": trial_dir,
            "min_len": min_len,
        })

    del eeg64
    gc.collect()
    return raw.subject_id, trials_out


def chunk_trials(trials: List[Dict], win_samples: int, hop_samples: int):
    X, YA, YB, D = [], [], [], []
    for tr in trials:
        x_t = tr["eeg"].T
        s = 0
        while s + win_samples <= tr["min_len"]:
            e = s + win_samples
            X.append(x_t[:, s:e])
            YA.append(tr["ya"][:, s:e])
            YB.append(tr["yb"][:, s:e])
            D.append(tr["dir"])
            s += hop_samples
    if not X:
        return np.empty((0,)), np.empty((0,)), np.empty((0,)), np.empty((0,))
    return np.stack(X), np.stack(YA), np.stack(YB), np.array(D, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Reproduce NeuroConformer-v4 + StickyHysteresisGate (8-Ch near_ear_expanded)")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--split-mode", type=str, default="original_80_20", choices=["original_80_20", "loso"])
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint-path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--window-sec", type=float, default=5.0)
    parser.add_argument("--hop-sec", type=float, default=1.0)
    parser.add_argument("--test-split", type=float, default=0.2)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--min-lag-samples", type=int, default=-2)
    parser.add_argument("--max-lag-samples", type=int, default=18)
    parser.add_argument("--head-type", type=str, default="linear")
    parser.add_argument("--arch", type=str, default="conformer")
    parser.add_argument("--subsample-stride", type=int, default=2)
    parser.add_argument("--use-sinc", action="store_true", default=True)
    parser.add_argument("--eeg-lowcut", type=float, default=1.0)
    parser.add_argument("--eeg-highcut", type=float, default=6.5)
    parser.add_argument("--alpha-lowcut", type=float, default=8.0)
    parser.add_argument("--alpha-highcut", type=float, default=13.0)
    parser.add_argument("--audio-lowpass", type=float, default=8.0)
    parser.add_argument("--loss-temp", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=0.35)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--head-dropout", type=float, default=0.35)
    parser.add_argument("--subband-mask-prob", type=float, default=0.30)
    parser.add_argument("--time-mask-prob", type=float, default=0.25)
    parser.add_argument("--channel-mask-prob", type=float, default=0.25)
    parser.add_argument("--include-onsets", action="store_true", default=True)
    parser.add_argument("--include-broadband", action="store_true", default=True)
    parser.add_argument("--adapt", action="store_true", default=True)
    parser.add_argument("--no-adapt", action="store_false", dest="adapt")
    parser.add_argument("--deep-adapt", action="store_true", default=False)
    parser.add_argument("--deep-adapt-lr", type=float, default=5e-4)
    parser.add_argument("--calib-trials", type=int, default=12)
    parser.add_argument("--calib-epochs", type=int, default=15)
    parser.add_argument("--calib-lr", type=float, default=1e-3)
    parser.add_argument("--l2-identity", type=float, default=0.05)
    parser.add_argument("--spatial-weight", type=float, default=0.0)
    parser.add_argument("--leaky-gamma", type=float, default=0.90)
    parser.add_argument("--gate-alpha", type=float, default=0.85)
    parser.add_argument("--gate-switch", type=float, default=0.20)
    parser.add_argument("--gate-maintain", type=float, default=0.08)
    parser.add_argument("--gate-step-sec", type=float, default=0.5)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"neuroconformer_{args.split_mode}_{'evalonly' if args.eval_only else f'seed{args.seed}'}"
    out_dir = args.output_root / "neuroconformer_reproduction" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    eeg_files = discover_dtu_subjects(args.eeg_root)
    mapping = load_audio_mapping(args.mapping_path)
    audio_idx = index_audio_files(args.audio_root)
    needed_wavs = sorted({
        p for mp in eeg_files for t in range(60)
        for p in resolve_trial_audio_pair(mapping, audio_idx, mp.stem.upper(), t)[:2] if p is not None
    }, key=lambda x: x.name.lower())
    gammatone_cache = extract_or_load_gammatone_cache(needed_wavs, args.output_root / "gammatone_8band_cache", n_jobs=min(4, os.cpu_count() or 2))

    print(f"[PREPROC] Preprocessing {len(eeg_files)} subjects in parallel for NeuroConformer-v4 (near_ear_expanded, 16ch dual-band + 17ch audio)...")
    subj_trials: Dict[str, List[Dict]] = {}
    for sid, tlist in Parallel(n_jobs=min(4, os.cpu_count() or 2), prefer="threads")(
        delayed(prepare_subject_trials)(mp, mapping, audio_idx, gammatone_cache, args) for mp in eeg_files
    ):
        subj_trials[sid] = tlist

    win_smp = int(args.window_sec * FS)
    hop_smp = int(args.hop_sec * FS)
    subjects = sorted(subj_trials.keys(), key=lambda s: int(s[1:]))

    if args.split_mode == "original_80_20":
        tr_trials, va_trials = [], []
        subject_test_data = {}
        for sid in subjects:
            tlist = subj_trials[sid]
            split_idx = int(math.floor(len(tlist) * (1.0 - args.test_split)))
            for idx, tr in enumerate(tlist[:split_idx]):
                (va_trials if idx % 10 == 0 else tr_trials).append(tr)
            te_sub = tlist[split_idx:]
            cal_sub = tlist[:min(args.calib_trials, split_idx)]
            subject_test_data[sid] = (
                [t["eeg"] for t in te_sub], [t["ya"] for t in te_sub], [t["yb"] for t in te_sub], [t["dir"] for t in te_sub],
                [t["eeg"] for t in cal_sub], [t["ya"] for t in cal_sub], [t["yb"] for t in cal_sub], [t["dir"] for t in cal_sub],
            )
        X_tr, YA_tr, YB_tr, D_tr = chunk_trials(tr_trials, win_smp, hop_smp)
        X_va, YA_va, YB_va, D_va = chunk_trials(va_trials, win_smp, hop_smp)
        print(f"[SPLIT original_80_20] Train chunks={len(X_tr)}, Val chunks={len(X_va)}, Test subjects={len(subject_test_data)}")
        summary, _ = train_and_evaluate_split(
            X_tr, YA_tr, YB_tr, D_tr, X_va, YA_va, YB_va, D_va,
            subject_test_data, args, device, save_ckpt_path=out_dir / f"neuroconformer_seed{args.seed}.pt",
        )
    else:
        all_subj_res = {}
        for te_sid in subjects:
            tr_trials, va_trials = [], []
            for sid in subjects:
                if sid == te_sid:
                    continue
                for idx, tr in enumerate(subj_trials[sid]):
                    (va_trials if idx % 10 == 0 else tr_trials).append(tr)
            te_sub = subj_trials[te_sid]
            subject_test_data = {
                te_sid: (
                    [t["eeg"] for t in te_sub], [t["ya"] for t in te_sub], [t["yb"] for t in te_sub], [t["dir"] for t in te_sub],
                    [], [], [], [],
                )
            }
            X_tr, YA_tr, YB_tr, D_tr = chunk_trials(tr_trials, win_smp, hop_smp)
            X_va, YA_va, YB_va, D_va = chunk_trials(va_trials, win_smp, hop_smp)
            fold_sum, _ = train_and_evaluate_split(X_tr, YA_tr, YB_tr, D_tr, X_va, YA_va, YB_va, D_va, subject_test_data, args, device)
            all_subj_res[te_sid] = fold_sum["subject_accuracies"][te_sid]
        means = {k: round(float(np.mean([v[k] for v in all_subj_res.values()])), 2) for k in next(iter(all_subj_res.values())).keys()}
        summary = {"split_mode": "loso", "means": means, "subject_accuracies": all_subj_res}

    (out_dir / "reproduction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame.from_dict(summary["subject_accuracies"], orient="index").to_csv(out_dir / "reproduction_per_subject.csv")
    print("\n=== NEUROCONFORMER-V4 REPRODUCTION MEANS ===")
    print(json.dumps(summary["means"], indent=2))
    print(f"Saved results to: {out_dir}")


if __name__ == "__main__":
    main()
