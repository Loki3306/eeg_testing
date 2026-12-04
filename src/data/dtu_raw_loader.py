"""Raw DTU BioSemi ActiveTwo EEG Loader (512 Hz continuous .mat files)."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import scipy.io as sio


# Authoritative 60 competing-talker trial intervals inside the 70 raw DTU event pairs
# (Interval 0 is baseline trigger 254; omitted intervals are single-talker or non-competing trials).
COMPETING_RAW_INTERVALS: List[int] = [
    1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22,
    23, 24, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42,
    43, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 61, 63, 65,
    66, 67, 68, 69,
]


@dataclass
class RawTrialRecord:
    trial_index: int        # 0..59 matching audio_mapping.json
    raw_interval_idx: int   # index into the 70 raw event pairs
    start_sample: int
    end_sample: int
    trigger_start: int
    trigger_end: int
    duration_sec: float


@dataclass
class RawSubjectData:
    subject_id: str
    file_path: Path
    fs_hz: float
    channel_names: List[str]
    scalp_indices: List[int]
    eeg_scalp: np.ndarray     # (N_samples, 64) float64
    veog: np.ndarray          # (N_samples,) EXG3 - EXG5
    heog: np.ndarray          # (N_samples,) EXG4 - EXG7
    trials: List[RawTrialRecord]


def _unwrap(val):
    cur = val
    while isinstance(cur, np.ndarray) and cur.size == 1:
        cur = cur[0, 0] if cur.ndim == 2 else cur.flat[0]
    return cur


def discover_dtu_subjects(eeg_root: Path) -> List[Path]:
    """Discovers S1.mat..S18.mat cleanly sorted by numeric subject index."""
    if not eeg_root.exists():
        raise FileNotFoundError(f"DTU EEG root does not exist: {eeg_root}")
    candidates = [p for p in eeg_root.rglob("*.mat") if "data_preproc" not in p.name.lower()]
    valid = []
    for p in candidates:
        stem = p.stem.upper()
        if stem.startswith("S") and stem[1:].isdigit():
            valid.append(p)
    by_stem = {p.stem.upper(): p for p in valid}
    return sorted(by_stem.values(), key=lambda p: int(p.stem[1:]))


def inspect_mat_metadata(mat_path: Path) -> Dict:
    """Inspects a raw DTU .mat file's struct fields, sampling rate, channels, and event pairs."""
    mat = sio.loadmat(str(mat_path), struct_as_record=False, squeeze_me=False)
    top_keys = [k for k in mat.keys() if not k.startswith("__")]
    if "data" not in mat:
        return {"file": str(mat_path), "top_keys": top_keys, "error": "Missing 'data' struct"}

    data = mat["data"][0, 0]
    fs = float(_unwrap(data.fsample[0, 0].eeg)) if hasattr(data, "fsample") else 512.0

    chan_names: List[str] = []
    if hasattr(data, "dim") and hasattr(data.dim[0, 0], "chan") and hasattr(data.dim[0, 0].chan[0, 0], "eeg"):
        for item in data.dim[0, 0].chan[0, 0].eeg[0, 0].ravel():
            chan_names.append(str(_unwrap(item)).strip())

    eeg_shape = tuple(data.eeg[0, 0].shape) if isinstance(data.eeg, np.ndarray) and data.eeg.dtype == object else tuple(np.asarray(data.eeg).shape)

    n_events = 0
    if hasattr(data, "event") and hasattr(data.event[0, 0], "eeg"):
        ev = data.event[0, 0].eeg[0, 0]
        n_events = int(len(ev.sample.ravel())) if hasattr(ev, "sample") else 0

    return {
        "subject_id": mat_path.stem.upper(),
        "file": str(mat_path),
        "top_keys": top_keys,
        "data_fields": list(getattr(data, "_fieldnames", [])),
        "fs_hz": fs,
        "eeg_shape": eeg_shape,
        "n_channels_total": len(chan_names),
        "channel_names": chan_names,
        "n_events": n_events,
        "n_event_pairs": n_events // 2,
    }


def load_raw_dtu_subject(mat_path: Path) -> RawSubjectData:
    """Loads full continuous 512 Hz BioSemi EEG, EOG, channel names, and 60 competing trial bounds."""
    mat = sio.loadmat(str(mat_path), struct_as_record=False, squeeze_me=False)
    data = mat["data"][0, 0]
    fs = float(_unwrap(data.fsample[0, 0].eeg)) if hasattr(data, "fsample") else 512.0

    chan_names: List[str] = []
    if hasattr(data, "dim") and hasattr(data.dim[0, 0], "chan") and hasattr(data.dim[0, 0].chan[0, 0], "eeg"):
        for item in data.dim[0, 0].chan[0, 0].eeg[0, 0].ravel():
            chan_names.append(str(_unwrap(item)).strip())
    else:
        chan_names = [f"EEG{i+1:02d}" for i in range(64)] + [f"EXG{i+1}" for i in range(8)] + ["Status"]

    name_to_idx = {n.upper(): i for i, n in enumerate(chan_names)}
    scalp_indices = [i for i, n in enumerate(chan_names) if not n.upper().startswith("EXG") and n.upper() != "STATUS"][:64]

    eeg_obj = data.eeg
    if isinstance(eeg_obj, np.ndarray) and eeg_obj.dtype == object and eeg_obj.size == 1:
        raw_sig = eeg_obj[0, 0].astype(np.float64)
    else:
        raw_sig = np.asarray(eeg_obj, dtype=np.float64)

    n_samples = raw_sig.shape[0]
    veog = (raw_sig[:, name_to_idx["EXG3"]] - raw_sig[:, name_to_idx["EXG5"]]).astype(np.float64) if ("EXG3" in name_to_idx and "EXG5" in name_to_idx) else np.zeros(n_samples)
    heog = (raw_sig[:, name_to_idx["EXG4"]] - raw_sig[:, name_to_idx["EXG7"]]).astype(np.float64) if ("EXG4" in name_to_idx and "EXG7" in name_to_idx) else np.zeros(n_samples)

    trials: List[RawTrialRecord] = []
    ev = data.event[0, 0].eeg[0, 0]
    samples = ev.sample.ravel()
    values = ev.value.ravel()
    n_pairs = len(samples) // 2
    intervals = [r for r in COMPETING_RAW_INTERVALS if 2 * r + 1 < len(samples)] if n_pairs >= 70 else list(range(n_pairs))

    for t_idx, r_idx in enumerate(intervals):
        s0 = int(_unwrap(samples[2 * r_idx]))
        s1 = int(_unwrap(samples[2 * r_idx + 1]))
        v0 = int(_unwrap(values[2 * r_idx])) if 2 * r_idx < len(values) else -1
        v1 = int(_unwrap(values[2 * r_idx + 1])) if 2 * r_idx + 1 < len(values) else -1
        trials.append(RawTrialRecord(
            trial_index=t_idx,
            raw_interval_idx=r_idx,
            start_sample=s0,
            end_sample=s1,
            trigger_start=v0,
            trigger_end=v1,
            duration_sec=(s1 - s0) / fs,
        ))

    return RawSubjectData(
        subject_id=mat_path.stem.upper(),
        file_path=mat_path,
        fs_hz=fs,
        channel_names=chan_names,
        scalp_indices=scalp_indices,
        eeg_scalp=raw_sig[:, scalp_indices],
        veog=veog,
        heog=heog,
        trials=trials,
    )
