"""Raw DTU BioSemi ActiveTwo EEG Loader (512 Hz continuous .mat files)."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import numpy as np
import scipy.io as sio


# Single-talker / baseline trigger codes in DTU raw BioSemi recordings
NON_COMPETING_TRIGGERS = {252, 254}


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


def select_competing_intervals_from_triggers(values_flat: List[int]) -> List[int]:
    """
    Dynamically identifies competing-talker trial intervals for any DTU subject.
    Each interval i has start trigger values_flat[2*i] and end trigger values_flat[2*i + 1].
    Triggers 252 and 254 mark baseline / single-talker presentations and are excluded.
    """
    n_pairs = len(values_flat) // 2
    competing = [
        i for i in range(n_pairs)
        if values_flat[2 * i] not in NON_COMPETING_TRIGGERS and values_flat[2 * i] < 250
    ]
    return competing


def discover_dtu_subjects(eeg_root: Path) -> List[Path]:
    """Discovers S1.mat..S18.mat cleanly sorted by numeric subject index."""
    if not eeg_root.exists():
        raise FileNotFoundError(f"DTU EEG root does not exist: {eeg_root}")
    candidates = [p for p in eeg_root.rglob("*.mat") if "data_preproc" not in p.name.lower()]
    valid = [p for p in candidates if p.stem.upper().startswith("S") and p.stem[1:].isdigit()]
    by_stem = {p.stem.upper(): p for p in valid}
    return sorted(by_stem.values(), key=lambda p: int(p.stem[1:]))


def inspect_mat_metadata(mat_path: Path) -> Dict:
    """Inspects a raw DTU .mat file's struct fields, sampling rate, channels, and trigger pairs."""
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
    competing_count = 0
    skipped_triggers = []
    if hasattr(data, "event") and hasattr(data.event[0, 0], "eeg"):
        ev = data.event[0, 0].eeg[0, 0]
        if hasattr(ev, "sample") and hasattr(ev, "value"):
            n_events = int(len(ev.sample.ravel()))
            vals = [int(_unwrap(v)) for v in ev.value.ravel()]
            comp = select_competing_intervals_from_triggers(vals)
            competing_count = len(comp)
            skipped_triggers = sorted({vals[2 * i] for i in range(len(vals) // 2) if i not in set(comp)})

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
        "n_competing_intervals": competing_count,
        "skipped_start_triggers": skipped_triggers,
    }


def load_raw_dtu_subject(mat_path: Path) -> RawSubjectData:
    """Loads full continuous 512 Hz BioSemi EEG, EOG, channel names, and dynamically selected competing trials."""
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
    values = [int(_unwrap(v)) for v in ev.value.ravel()]
    intervals = select_competing_intervals_from_triggers(values)
    if len(intervals) != 60:
        print(f"[WARNING] {mat_path.stem}: expected 60 competing trials via trigger filter, got {len(intervals)}")

    for t_idx, r_idx in enumerate(intervals):
        s0 = int(_unwrap(samples[2 * r_idx]))
        s1 = int(_unwrap(samples[2 * r_idx + 1]))
        v0 = values[2 * r_idx]
        v1 = values[2 * r_idx + 1]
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
