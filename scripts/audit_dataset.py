"""
Stage A1: Kaggle CPU Dataset Audit for Raw DTU EEG (18 subjects) & Audio.
Produces 01_dataset_inventory.json and 01_dataset_inventory.csv inside --output-root.
"""

import argparse
import json
import sys
from pathlib import Path
import pandas as pd
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import DTU_EEG_ROOT, DTU_AUDIO_ROOT, OUTPUT_ROOT, AUDIO_MAPPING_PATH
from configs.montage_config import TARGET_CHANNELS, REFERENCE_8CH_EXPANDED, REFERENCE_8CH_STRICT, resolve_channel_indices
from src.data.dtu_raw_loader import discover_dtu_subjects, inspect_mat_metadata, load_raw_dtu_subject
from src.data.audio_mapping import load_audio_mapping, index_audio_files, resolve_trial_audio_pair


def main():
    parser = argparse.ArgumentParser(description="Stage A1: Audit DTU Raw EEG and Audio datasets on Kaggle.")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--max-subjects", type=int, default=None, help="Optional subset limit for quick check")
    args = parser.parse_args()

    out_dir = args.output_root / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    eeg_files = discover_dtu_subjects(args.eeg_root)
    if args.max_subjects:
        eeg_files = eeg_files[:args.max_subjects]

    mapping = load_audio_mapping(args.mapping_path)
    audio_idx = index_audio_files(args.audio_root)

    # Inspect audio headers quickly
    audio_stats = {}
    for fname, apath in audio_idx.items():
        try:
            sr, wav = wavfile.read(str(apath))
            audio_stats[fname] = {
                "sample_rate": int(sr),
                "channels": int(wav.shape[1]) if wav.ndim > 1 else 1,
                "duration_sec": round(len(wav) / float(sr), 3),
            }
        except Exception as e:
            audio_stats[fname] = {"error": str(e)}

    subj_rows = []
    trial_rows = []
    missing_report = []

    for mp in eeg_files:
        print(f"[AUDIT] Inspecting {mp.name} ...")
        meta = inspect_mat_metadata(mp)
        if "error" in meta:
            missing_report.append(meta)
            continue

        ch_names = meta["channel_names"]
        try:
            idx_6 = resolve_channel_indices(ch_names, TARGET_CHANNELS)
            has_6 = True
        except ValueError as e:
            idx_6 = []
            has_6 = False
            missing_report.append({"subject": mp.stem, "issue": f"Target 6-ch error: {e}"})

        try:
            idx_8_exp = resolve_channel_indices(ch_names, REFERENCE_8CH_EXPANDED)
            has_8_exp = True
        except ValueError:
            idx_8_exp = []
            has_8_exp = False

        try:
            idx_8_str = resolve_channel_indices(ch_names, REFERENCE_8CH_STRICT)
            has_8_str = True
        except ValueError:
            idx_8_str = []
            has_8_str = False

        raw = load_raw_dtu_subject(mp)
        n_matched_audio = 0
        for tr in raw.trials:
            pa, pb, tmeta = resolve_trial_audio_pair(mapping, audio_idx, raw.subject_id, tr.trial_index)
            if tmeta.get("attended_exists") and tmeta.get("unattended_exists"):
                n_matched_audio += 1
            else:
                missing_report.append({"subject": raw.subject_id, "trial": tr.trial_index, "issue": "Missing audio file", **tmeta})
            trial_rows.append({
                "subject_id": raw.subject_id,
                "trial_index": tr.trial_index,
                "raw_interval_idx": tr.raw_interval_idx,
                "duration_sec": round(tr.duration_sec, 3),
                "trigger_start": tr.trigger_start,
                "trigger_end": tr.trigger_end,
                "attended_speaker": tmeta.get("attended_speaker", "unknown"),
                "attended_file": tmeta.get("attended_file", ""),
                "unattended_file": tmeta.get("unattended_file", ""),
                "audio_ready": bool(tmeta.get("attended_exists") and tmeta.get("unattended_exists")),
            })

        subj_rows.append({
            "subject_id": raw.subject_id,
            "fs_hz": raw.fs_hz,
            "eeg_shape": list(meta["eeg_shape"]),
            "n_channels_total": meta["n_channels_total"],
            "n_event_pairs_total": meta.get("n_event_pairs", 0),
            "skipped_start_triggers": str(meta.get("skipped_start_triggers", [])),
            "n_trials_competing": len(raw.trials),
            "n_trials_audio_matched": n_matched_audio,
            "target_6ch_verified": has_6,
            "target_6ch_indices": idx_6,
            "ref_8ch_expanded_verified": has_8_exp,
            "ref_8ch_strict_verified": has_8_str,
        })

    inv_json = {
        "eeg_root": str(args.eeg_root),
        "audio_root": str(args.audio_root),
        "target_channels": TARGET_CHANNELS,
        "n_subjects_found": len(subj_rows),
        "n_audio_files_found": len(audio_idx),
        "audio_sample_stats": {k: audio_stats[k] for k in sorted(audio_stats)[:10]},
        "subjects": subj_rows,
        "missing_or_corrupted": missing_report,
    }

    (out_dir / "01_dataset_inventory.json").write_text(json.dumps(inv_json, indent=2), encoding="utf-8")
    pd.DataFrame(subj_rows).to_csv(out_dir / "01_dataset_inventory.csv", index=False)
    pd.DataFrame(trial_rows).to_csv(out_dir / "01_trial_inventory.csv", index=False)
    print(f"\n[DONE] Audited {len(subj_rows)} subjects, {len(trial_rows)} trials. Issues: {len(missing_report)}")
    print(f"       Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
