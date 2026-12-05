"""
Gate 1 Diagnostic Runner: Six-Channel Causal Ridge LOSO vs LOTO vs Story-Block LOBO.

Executes all three protocols + all 5 negative controls on strictly 6-physical-channel EEG
(`FT7, T7, TP7, FT8, T8, TP8` sliced prior to preprocessing in physical uV, zero `filtfilt`,
zero `resample_poly` lookahead, zero test-trial normalization, zero window-boundary lookahead).
"""

from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tracemalloc
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import AUDIO_MAPPING_PATH, DTU_AUDIO_ROOT, DTU_EEG_ROOT, OUTPUT_ROOT
from src.data.audio_mapping import index_audio_files, load_audio_mapping, resolve_trial_audio_pair
from src.data.dtu_raw_loader import discover_dtu_subjects, load_raw_dtu_subject
from src.evaluation.causal_ridge_diagnostic import (
    DEFAULT_ALPHAS,
    PreparedRidgeTrial,
    compute_subject_level_statistics,
    identify_and_validate_story_blocks,
    prepare_ridge_trial,
    run_lobo_ridge_protocol,
    run_loso_ridge_protocol,
    run_loto_ridge_protocol,
)
from src.preprocessing.experimental.hardware_compatible_causal_preproc import (
    StrictCausalHardwarePreprocessor,
    extract_strict_6ch_physical_uv,
    extract_strictly_causal_broadband_envelope,
)

FS = 64


def _git_commit_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _peak_rss_mb() -> float:
    status_p = Path("/proc/self/status")
    if status_p.exists():
        for line in status_p.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:") or line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / 1024.0, 2)
    _, peak = tracemalloc.get_traced_memory()
    return round(peak / (1024.0 * 1024.0), 2)


def precompute_strict_causal_envelope_cache(wav_paths: List[Path], cache_dir: Path, n_jobs: int = 4) -> Dict[str, np.ndarray]:
    """Extracts strictly causal broadband speech envelope (unnormalized physical envelope @ 64 Hz)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    uniq = sorted({p.resolve(): p for p in wav_paths if p is not None}.values(), key=lambda x: x.name.lower())

    def _work(wp: Path) -> Tuple[str, np.ndarray]:
        out_p = cache_dir / f"{wp.stem}_strictcausal_bbenv_{FS}hz_v1.npy"
        if out_p.exists():
            return wp.name.lower(), np.load(out_p)
        raw_fs, wav = wavfile.read(str(wp))
        bb_env = extract_strictly_causal_broadband_envelope(wav, fs=int(raw_fs), target_fs=FS)
        np.save(out_p, bb_env)
        return wp.name.lower(), bb_env

    return dict(Parallel(n_jobs=n_jobs, prefer="threads")(delayed(_work)(p) for p in uniq))


def prepare_subject_strict_6ch_uv(
    mat_path: Path,
    subj_block_info: Dict,
    mapping: Dict,
    audio_idx: Dict[str, Path],
    env_dict: Dict[str, np.ndarray],
    cache_dir: Path,
    max_lag_samples: int = 16,
) -> Tuple[str, List[PreparedRidgeTrial], Dict[str, float]]:
    sid = mat_path.stem.upper()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{sid}_strict6ch_uv_none_dc1_{FS}hz_v1.npz"

    if cache_path.exists():
        npz = np.load(cache_path, allow_pickle=True)
        meta = json.loads(str(npz["meta_json"]))
        raw_records = [(m, npz[f"eeg_uv_{i}"]) for i, m in enumerate(meta)]
    else:
        raw = load_raw_dtu_subject(mat_path)
        scalp_names = [raw.channel_names[i] for i in raw.scalp_indices]
        pre = StrictCausalHardwarePreprocessor(raw_fs=int(round(raw.fs_hz)), target_fs=FS, car_mode="none", use_dc_blocker=True)
        save_dict, meta, raw_records = {}, [], []

        for tr in raw.trials:
            pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, sid, tr.trial_index)
            if pa is None or pb is None:
                continue
            fa, fb = pa.name.lower(), pb.name.lower()
            if fa not in env_dict or fb not in env_dict:
                continue
            # Strictly slice ONLY the 6 physical channels BEFORE preprocessing (BioSemi raw is in uV)
            seg_6_uv = extract_strict_6ch_physical_uv(raw.eeg_scalp[tr.start_sample : tr.end_sample], scalp_names, input_unit="uV")
            y64_uv, _ = pre.process_chunk(seg_6_uv, state=pre.reset_state())
            ml = min(len(y64_uv), len(env_dict[fa]), len(env_dict[fb]))
            if ml < 20 * FS:
                continue
            idx_i = len(meta)
            arr_uv = y64_uv[:ml].astype(np.float32)
            m_rec = {"trial_index": int(tr.trial_index), "fa": fa, "fb": fb, "min_len": int(ml)}
            save_dict[f"eeg_uv_{idx_i}"] = arr_uv
            meta.append(m_rec)
            raw_records.append((m_rec, arr_uv))

        del raw.eeg_scalp, raw.veog, raw.heog
        gc.collect()
        save_dict["meta_json"] = np.array(json.dumps(meta))
        np.savez_compressed(cache_path, **save_dict)

    t_meta_by_idx = {t["trial_index"]: t for t in subj_block_info["trials"]}
    prepared: List[PreparedRidgeTrial] = []
    rms_list, lr_ratio_list = [], []
    for m_rec, eeg_uv in raw_records:
        tid = int(m_rec["trial_index"])
        tm = t_meta_by_idx[tid]
        pt = prepare_ridge_trial(
            subject_id=sid,
            trial_index=tid,
            block_id=int(tm["block_id"]),
            attended_story=tm["attended_story"],
            attended_speaker=tm["attended_speaker"],
            eeg_6ch_uv=eeg_uv,
            env_a=env_dict[m_rec["fa"]],
            env_b=env_dict[m_rec["fb"]],
            fs_hz=float(FS),
            max_lag_samples=max_lag_samples,
        )
        prepared.append(pt)
        rms_list.append(float(np.sqrt(np.mean(eeg_uv.astype(np.float64) ** 2))))
        vl = float(np.mean(np.var(eeg_uv[:, :3].astype(np.float64), axis=0)))
        vr = float(np.mean(np.var(eeg_uv[:, 3:6].astype(np.float64), axis=0)))
        lr_ratio_list.append(vl / (vr + 1e-8))

    sig_diag = {
        "uv_rms_mean": round(float(np.mean(rms_list)), 2),
        "lr_var_ratio": round(float(np.mean(lr_ratio_list)), 3),
        "n_eligible_trials": len(prepared),
        "n_story_blocks": len({p.block_id for p in prepared}),
    }
    return sid, prepared, sig_diag


def main():
    parser = argparse.ArgumentParser(description="Gate 1 Six-Channel Causal Ridge LOSO / LOTO / LOBO Diagnostic")
    parser.add_argument("--exp-name", type=str, default="gate1_ridge_loso_loto_lobo")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT / "gate1")
    parser.add_argument("--cache-root", type=Path, default=OUTPUT_ROOT / "gate1" / "shared_strict_caches")
    parser.add_argument("--max-lag", type=int, default=16)
    parser.add_argument("--seed", type=int, default=44)
    args = parser.parse_args()

    tracemalloc.start()
    t_start = time.perf_counter()
    out_dir = args.output_root / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    mapping = load_audio_mapping(args.mapping_path)
    block_report = identify_and_validate_story_blocks(mapping)
    (out_dir / "split_validation_report.json").write_text(json.dumps(block_report, indent=2), encoding="utf-8")
    print(f"[1/5] Validated 18 subjects, {sum(v['n_blocks'] for v in block_report.values())} story blocks.", flush=True)

    eeg_files = discover_dtu_subjects(args.eeg_root)
    audio_idx = index_audio_files(args.audio_root)
    needed_wavs = sorted(
        {p for mp_f in eeg_files for t in range(60) for p in resolve_trial_audio_pair(mapping, audio_idx, mp_f.stem.upper(), t)[:2] if p is not None},
        key=lambda x: x.name.lower(),
    )

    n_jobs = min(4, os.cpu_count() or 2)
    t_pre0 = time.perf_counter()
    print(f"[2/5] Loading/caching {len(needed_wavs)} causal broadband audio envelopes...", flush=True)
    env_dict = precompute_strict_causal_envelope_cache(needed_wavs, args.cache_root / "audio_bbenv_64hz", n_jobs=n_jobs)
    print(f"[2/5] Audio cache ready ({time.perf_counter() - t_pre0:.1f}s).", flush=True)

    t_eeg0 = time.perf_counter()
    print(f"[3/5] Preparing 6-ch physical uV EEG for {len(eeg_files)} subjects...", flush=True)
    prep_out = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(prepare_subject_strict_6ch_uv)(
            mp_f, block_report[mp_f.stem.upper()], mapping, audio_idx, env_dict, args.cache_root / "eeg_6ch_uv_64hz", args.max_lag
        )
        for mp_f in eeg_files
    )
    t_pre_sec = round(time.perf_counter() - t_pre0, 2)
    print(f"[3/5] EEG prep ready ({time.perf_counter() - t_eeg0:.1f}s).", flush=True)

    subj_trials = {sid: trs for sid, trs, _ in prep_out}
    subj_sig_diag = {sid: d for sid, _, d in prep_out}

    t0 = time.perf_counter()
    print("[4/5] Running LOSO (18 folds)...", flush=True)
    loso_res = run_loso_ridge_protocol(subj_trials, alphas=DEFAULT_ALPHAS, fs_hz=float(FS), max_lag_samples=args.max_lag, seed=args.seed)
    t_loso = round(time.perf_counter() - t0, 2)
    print(f"[4/5] LOSO done ({t_loso}s).", flush=True)

    t0 = time.perf_counter()
    print("[5/5] Running LOTO (1,080 folds)...", flush=True)
    loto_res = run_loto_ridge_protocol(subj_trials, alphas=DEFAULT_ALPHAS, fs_hz=float(FS), max_lag_samples=args.max_lag, seed=args.seed)
    t_loto = round(time.perf_counter() - t0, 2)
    print(f"[5/5] LOTO done ({t_loto}s). Running LOBO (98 folds)...", flush=True)

    t0 = time.perf_counter()
    lobo_res = run_lobo_ridge_protocol(subj_trials, alphas=DEFAULT_ALPHAS, fs_hz=float(FS), max_lag_samples=args.max_lag, seed=args.seed)
    t_lobo = round(time.perf_counter() - t0, 2)
    print(f"[5/5] LOBO done ({t_lobo}s). Computing bootstrap CIs...", flush=True)

    stats_summary = compute_subject_level_statistics(loso_res, loto_res, lobo_res, n_boot=10000, seed=args.seed)
    runtime_info = {
        "git_commit": _git_commit_hash(),
        "preproc_and_stats_sec": t_pre_sec,
        "loso_18fold_sec": t_loso,
        "loto_1080fold_sec": t_loto,
        "lobo_98fold_sec": t_lobo,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "peak_memory_mb": _peak_rss_mb(),
    }

    subjects = sorted(subj_trials.keys(), key=lambda s: int(s[1:]))
    comp_rows = []
    for s in subjects:
        lo, lt, lb = loso_res["per_subject"][s], loto_res["per_subject"][s], lobo_res["per_subject"][s]
        sd = subj_sig_diag[s]
        comp_rows.append(
            {
                "subject": s,
                "n_trials": sd["n_eligible_trials"],
                "n_blocks": sd["n_story_blocks"],
                "uv_rms": sd["uv_rms_mean"],
                "lr_var_ratio": sd["lr_var_ratio"],
                "loso_t1": lo["t1_5s_acc"],
                "loto_t1": lt["t1_5s_acc"],
                "lobo_t1": lb["t1_5s_acc"],
                "delta_loto_loso_t1": round(lt["t1_5s_acc"] - lo["t1_5s_acc"], 2),
                "delta_lobo_loso_t1": round(lb["t1_5s_acc"] - lo["t1_5s_acc"], 2),
                "delta_loto_lobo_t1": round(lt["t1_5s_acc"] - lb["t1_5s_acc"], 2),
                "loso_sticky": lo["sticky_5s"],
                "loto_sticky": lt["sticky_5s"],
                "lobo_sticky": lb["sticky_5s"],
                "loso_20s": lo["acc_20s"],
                "loto_20s": lt["acc_20s"],
                "lobo_20s": lb["acc_20s"],
                "loso_sh10": lo["ctrl_time_shift_10s"],
                "loto_sh10": lt["ctrl_time_shift_10s"],
                "lobo_sh10": lb["ctrl_time_shift_10s"],
                "loso_mm": lo["ctrl_mismatched_trial"],
                "loto_mm": lt["ctrl_mismatched_trial"],
                "lobo_mm": lb["ctrl_mismatched_trial"],
            }
        )
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(out_dir / "per_subject_comparison.csv", index=False)
    pd.DataFrame(loso_res["trial_rows"]).to_csv(out_dir / "per_trial_loso.csv", index=False)
    pd.DataFrame(loto_res["trial_rows"]).to_csv(out_dir / "per_trial_loto.csv", index=False)
    pd.DataFrame(lobo_res["trial_rows"]).to_csv(out_dir / "per_trial_lobo.csv", index=False)

    oof_pack = {}
    for proto_name, res in (("loso", loso_res), ("loto", loto_res), ("lobo", lobo_res)):
        for s in subjects:
            oof_pack[f"{proto_name}_{s}_trial_ids"] = res["oof"][s]["trial_ids"]
            oof_pack[f"{proto_name}_{s}_margins_5s"] = res["oof"][s]["margins_5s"]
    np.savez_compressed(out_dir / "oof_predictions.npz", **oof_pack)

    full_out = {
        "exp_name": args.exp_name,
        "runtime_and_resources": runtime_info,
        "statistics": stats_summary,
        "per_subject_loso": loso_res["per_subject"],
        "per_subject_loto": loto_res["per_subject"],
        "per_subject_lobo": lobo_res["per_subject"],
        "signal_diagnostics": subj_sig_diag,
    }
    (out_dir / "summary_statistics.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")

    print("\n=== GATE 1 CAUSAL RIDGE DIAGNOSTIC SUMMARY ===")
    print("Runtime & Resources:", json.dumps(runtime_info, indent=2))
    print("\n--- Per-Subject T1 (5s) & Time-Shift Controls ---")
    print(df_comp[["subject", "n_blocks", "loso_t1", "loto_t1", "lobo_t1", "delta_loto_loso_t1", "delta_lobo_loso_t1", "delta_loto_lobo_t1", "loto_sh10", "lobo_sh10"]].to_string(index=False))
    print("\n--- Protocol Means & 95% Subject Bootstrap CIs ---")
    for p in ("LOSO", "LOTO", "LOBO"):
        ps = stats_summary["protocols"][p]
        print(
            f"  {p:4s} | T1={ps['t1_5s_acc']['mean']:.2f}% {ps['t1_5s_acc']['ci95']} | "
            f"Sticky={ps['sticky_5s']['mean']:.2f}% (cov={ps['sticky_cov']['mean']:.1f}%) | "
            f"20s={ps['acc_20s']['mean']:.2f}% | Zero={ps['ctrl_zero_eeg']['mean']:.2f}% | "
            f"Shuf={ps['ctrl_shuf_eeg']['mean']:.2f}% | Swap={ps['ctrl_swap_ab']['mean']:.2f}% | "
            f"MM={ps['ctrl_mismatched_trial']['mean']:.2f}% | Sh10={ps['ctrl_time_shift_10s']['mean']:.2f}%"
        )
    print("\n--- Paired Subject-Level Comparisons (t1_5s_acc) ---")
    for k, v in stats_summary["paired_comparisons"].items():
        d = v["t1_5s_acc"]
        print(
            f"  {k:16s} | diff={d['mean_diff']:+.2f} pp (95% CI {d['ci95_diff']}, "
            f"{d['positive_subjects']}/{d['n_subjects']} pos, Wilcoxon p={d['wilcoxon_p']:.4f}, t-test p={d['paired_t_p']:.4f})"
        )


if __name__ == "__main__":
    main()
