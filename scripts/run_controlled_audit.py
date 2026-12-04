"""
Controlled Diagnosis Suite:
  Exp A1: 8-Ch (near_ear_expanded) Ridge + Gammatone (Zero-Phase sosfiltfilt, matching train_ridge_loso.py)
  Exp A2: 8-Ch (near_ear_expanded) Ridge + Gammatone (Causal sosfilt)
  Exp B1: 6-Ch (TARGET_CHANNELS)     Ridge + Gammatone (Zero-Phase sosfiltfilt)
  Exp B2: 6-Ch (TARGET_CHANNELS)     Ridge + Gammatone (Causal sosfilt)
  Exp E:  Negative Controls on 6-Ch Zero-Phase (shuffled EEG time, shuffled labels, zero EEG, mismatched trials)

All experiments run on IDENTICAL 18-subject DTU LOSO folds.
"""

import argparse
import gc
import json
import sys
from copy import deepcopy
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
from configs.montage_config import TARGET_CHANNELS, REFERENCE_8CH_EXPANDED, resolve_channel_indices
from configs.experiment_config import StageAConfig
from src.data.dtu_raw_loader import discover_dtu_subjects, load_raw_dtu_subject
from src.data.audio_mapping import load_audio_mapping, index_audio_files, resolve_trial_audio_pair
from src.preprocessing.causal_eeg import (
    CausalEEGPreprocessor, extract_bandpass_causal, extract_lowpass_zerophase, zscore_per_trial,
)
from src.audio.gammatone import precompute_audio_cache_parallel
from src.evaluation.ridge_baseline import evaluate_loso_ridge
from src.evaluation.metrics import subject_summary_stats, paired_montage_comparison


def load_paired_datasets(
    eeg_root: Path, audio_root: Path, mapping_path: Path, cache_dir: Path, cfg: StageAConfig, max_subjects=None
):
    eeg_files = discover_dtu_subjects(eeg_root)
    if max_subjects:
        eeg_files = eeg_files[:max_subjects]

    mapping = load_audio_mapping(mapping_path)
    audio_idx = index_audio_files(audio_root)

    needed_wavs = set()
    for mp in eeg_files:
        sid = mp.stem.upper()
        for t in range(60):
            pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, sid, t)
            if pa:
                needed_wavs.add(pa)
            if pb:
                needed_wavs.add(pb)

    print(f"[CACHE] Extracting/loading Gammatone envelopes (zero-phase & causal) for {len(needed_wavs)} WAVs...")
    cache_zp = precompute_audio_cache_parallel(
        needed_wavs, cache_dir / "audio_gammatone_cache", mode="broadband_zp",
        audio_lowpass_hz=AUDIO_LOWPASS_HZ, target_fs=int(TARGET_FS_HZ), n_jobs=cfg.n_jobs,
    )
    cache_c = precompute_audio_cache_parallel(
        needed_wavs, cache_dir / "audio_gammatone_cache", mode="broadband",
        audio_lowpass_hz=AUDIO_LOWPASS_HZ, target_fs=int(TARGET_FS_HZ), n_jobs=cfg.n_jobs,
    )

    exp_keys = ["A1_8ch_zerophase", "A2_8ch_causal", "B1_6ch_zerophase", "B2_6ch_causal"]
    out: Dict[str, Dict[str, List[Dict]]] = {k: {} for k in exp_keys}

    def _proc(mp: Path):
        raw = load_raw_dtu_subject(mp)
        scalp_names = [raw.channel_names[i] for i in raw.scalp_indices]
        idx_8 = resolve_channel_indices(scalp_names, REFERENCE_8CH_EXPANDED)
        idx_6 = resolve_channel_indices(scalp_names, TARGET_CHANNELS)

        preproc = CausalEEGPreprocessor()
        eeg64_zp = preproc.preprocess_continuous_to_64hz(raw.eeg_scalp, raw.veog, raw.heog, use_car=True, use_eog=True, zero_phase=True)
        eeg64_c = preproc.preprocess_continuous_to_64hz(raw.eeg_scalp, raw.veog, raw.heog, use_car=True, use_eog=True, zero_phase=False)
        del raw.eeg_scalp, raw.veog, raw.heog
        gc.collect()

        sub_out = {k: [] for k in exp_keys}
        for tr in raw.trials:
            pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, raw.subject_id, tr.trial_index)
            if pa is None or pb is None:
                continue
            s0, s1 = tr.start_sample // 8, tr.end_sample // 8
            if (s1 - s0) < int(10 * TARGET_FS_HZ):
                continue

            ea_zp, eb_zp = cache_zp.get(pa.name.lower()), cache_zp.get(pb.name.lower())
            ea_c, eb_c = cache_c.get(pa.name.lower()), cache_c.get(pb.name.lower())
            if ea_zp is None or eb_zp is None or ea_c is None or eb_c is None:
                continue

            for key, eeg64, idx, is_zp, ea, eb in [
                ("A1_8ch_zerophase", eeg64_zp, idx_8, True, ea_zp, eb_zp),
                ("A2_8ch_causal",    eeg64_c,  idx_8, False, ea_c, eb_c),
                ("B1_6ch_zerophase", eeg64_zp, idx_6, True, ea_zp, eb_zp),
                ("B2_6ch_causal",    eeg64_c,  idx_6, False, ea_c, eb_c),
            ]:
                chunk = eeg64[s0:s1, idx]
                filt = extract_lowpass_zerophase(chunk, LOWPASS_RIDGE_HZ, TARGET_FS_HZ) if is_zp else extract_bandpass_causal(chunk, HIGHPASS_RIDGE_HZ, LOWPASS_RIDGE_HZ, TARGET_FS_HZ)
                ez = zscore_per_trial(filt, axis=0)
                ml = min(len(ez), len(ea), len(eb))
                sub_out[key].append({
                    "trial_index": tr.trial_index,
                    "eeg": ez[:ml],
                    "env_att": zscore_per_trial(ea[:ml], axis=0),
                    "env_unatt": zscore_per_trial(eb[:ml], axis=0),
                })
        del eeg64_zp, eeg64_c
        gc.collect()
        return raw.subject_id, sub_out

    for sid, sout in Parallel(n_jobs=2, prefer="threads")(delayed(_proc)(mp) for mp in eeg_files):
        print(f"  [OK] {sid} ({len(sout['B1_6ch_zerophase'])} trials)")
        for k, v in sout.items():
            if v:
                out[k][sid] = v
    return out


def make_negative_controls(base_6ch: Dict[str, List[Dict]], seed: int = 44) -> Dict[str, Dict[str, List[Dict]]]:
    rng = np.random.default_rng(seed)
    ctrls = {
        "E1_shuffled_eeg_time": {},
        "E2_shuffled_labels": {},
        "E3_zero_eeg": {},
        "E4_mismatched_trial": {},
    }
    for sid, trials in base_6ch.items():
        n = len(trials)
        ctrls["E1_shuffled_eeg_time"][sid] = []
        ctrls["E2_shuffled_labels"][sid] = []
        ctrls["E3_zero_eeg"][sid] = []
        ctrls["E4_mismatched_trial"][sid] = []
        for i, tr in enumerate(trials):
            perm = rng.permutation(len(tr["eeg"]))
            ctrls["E1_shuffled_eeg_time"][sid].append({**tr, "eeg": tr["eeg"][perm]})

            swap = rng.random() < 0.5
            ctrls["E2_shuffled_labels"][sid].append({
                "trial_index": tr["trial_index"], "eeg": tr["eeg"],
                "env_att": tr["env_unatt"] if swap else tr["env_att"],
                "env_unatt": tr["env_att"] if swap else tr["env_unatt"],
            })

            ctrls["E3_zero_eeg"][sid].append({**tr, "eeg": np.zeros_like(tr["eeg"])})

            j = (i + 1) % n
            ml = min(len(tr["eeg"]), len(trials[j]["env_att"]), len(trials[j]["env_unatt"]))
            ctrls["E4_mismatched_trial"][sid].append({
                "trial_index": tr["trial_index"], "eeg": tr["eeg"][:ml],
                "env_att": trials[j]["env_att"][:ml], "env_unatt": trials[j]["env_unatt"][:ml],
            })
    return ctrls


def main():
    parser = argparse.ArgumentParser(description="Controlled 8-ch vs 6-ch Ridge Audit + Negative Controls")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--max-subjects", type=int, default=None)
    args = parser.parse_args()

    cfg = StageAConfig()
    out_dir = args.output_root / "controlled_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_paired_datasets(args.eeg_root, args.audio_root, args.mapping_path, args.output_root, cfg, args.max_subjects)
    ctrls = make_negative_controls(datasets["B1_6ch_zerophase"], seed=cfg.seed)
    all_exps = {**datasets, **ctrls}

    summary_rows = []
    per_exp_subj = {}
    for exp_name, subj_data in all_exps.items():
        print(f"\n=== Running LOSO Ridge: {exp_name} ===")
        res = evaluate_loso_ridge(subj_data, cfg.ridge_alphas, cfg.eval_windows_sec, fs_hz=TARGET_FS_HZ, max_lag_samples=16, n_jobs=cfg.n_jobs)
        df = pd.DataFrame([{"subject": s, **v} for s, v in res["per_subject"].items()])
        df.to_csv(out_dir / f"{exp_name}_subject_results.csv", index=False)
        per_exp_subj[exp_name] = res["per_subject"]

        row = {"experiment": exp_name, "n_subjects": len(df)}
        for w in cfg.eval_windows_sec:
            col = f"acc_{w:.0f}s"
            st = subject_summary_stats(df[col].tolist())
            row[col] = round(st["mean_acc"] * 100, 2)
            row[f"{col}_p"] = round(st["p_vs_chance"], 4)
        st_f = subject_summary_stats(df["acc_full_trial"].tolist())
        row["acc_full_trial"] = round(st_f["mean_acc"] * 100, 2)
        row["acc_full_trial_p"] = round(st_f["p_vs_chance"], 4)
        summary_rows.append(row)

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_dir / "controlled_audit_summary.csv", index=False)

    # Paired comparison A1 (8ch ZP) vs B1 (6ch ZP)
    subjs = sorted(per_exp_subj["A1_8ch_zerophase"].keys(), key=lambda s: int(s[1:]))
    paired = {}
    for w in cfg.eval_windows_sec:
        k = f"acc_{w:.0f}s"
        a8 = [per_exp_subj["A1_8ch_zerophase"][s][k] for s in subjs]
        a6 = [per_exp_subj["B1_6ch_zerophase"][s][k] for s in subjs]
        paired[k] = paired_montage_comparison(a6, a8)
    (out_dir / "paired_6ch_vs_8ch_zerophase.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")

    print("\n=== CONTROLLED AUDIT SUMMARY ===")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()
