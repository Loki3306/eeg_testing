"""EEG-to-audio trial mapping resolver using verified dataset metadata (audio_mapping.json)."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def load_audio_mapping(mapping_path: Path) -> Dict:
    if not mapping_path.exists():
        raise FileNotFoundError(f"audio_mapping.json not found at {mapping_path}")
    with open(mapping_path, "r", encoding="utf-8") as f:
        return json.load(f)


def index_audio_files(audio_root: Path) -> Dict[str, Path]:
    """Recursively indexes all .wav files under audio_root by lowercase filename."""
    if not audio_root.exists():
        raise FileNotFoundError(f"DTU audio root does not exist: {audio_root}")
    idx: Dict[str, Path] = {}
    for p in audio_root.rglob("*.wav"):
        idx[p.name.lower()] = p
    return idx


def resolve_trial_audio_pair(
    mapping: Dict,
    audio_index: Dict[str, Path],
    subject_id: str,
    trial_index: int,
) -> Tuple[Optional[Path], Optional[Path], Dict]:
    """
    Resolves (attended_wav_path, unattended_wav_path, meta) for a subject & trial index.
    Per DTU protocol in audio_mapping.json: wavA is ALWAYS attended, wavB is ALWAYS unattended.
    """
    sub_key = subject_id.split("_")[0].upper()
    t_key = f"trial_{trial_index}"
    t_info = mapping.get(sub_key, {}).get(t_key, {})
    if not t_info:
        return None, None, {"error": f"No mapping entry for {sub_key}/{t_key}"}

    fa = t_info.get("wavA", {}).get("filename", "")
    fb = t_info.get("wavB", {}).get("filename", "")
    pa = audio_index.get(fa.lower())
    pb = audio_index.get(fb.lower())

    attended_spk = "male" if "aske" in fa.lower() else ("female" if "marianne" in fa.lower() else "unknown")
    meta = {
        "subject_id": sub_key,
        "trial_index": trial_index,
        "attended_file": fa,
        "unattended_file": fb,
        "attended_speaker": attended_spk,
        "attended_exists": pa is not None,
        "unattended_exists": pb is not None,
    }
    return pa, pb, meta
