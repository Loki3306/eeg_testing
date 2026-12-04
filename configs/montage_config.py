"""Authoritative DTU 64-channel layout and hardware-matched 6-channel vs 8-channel montages."""

from typing import Dict, List

# Authoritative DTU 64-Channel BioSemi ActiveTwo Scalp Mapping (verified against S1.mat data.dim.chan.eeg)
DTU_SCALP_CHANNELS: Dict[int, str] = {
    0: "Fp1", 1: "AF7", 2: "AF3", 3: "F1", 4: "F3", 5: "F5", 6: "F7", 7: "FT7", 8: "FC5",
    9: "FC3", 10: "FC1", 11: "C1", 12: "C3", 13: "C5", 14: "T7", 15: "TP7", 16: "CP5",
    17: "CP3", 18: "CP1", 19: "P1", 20: "P3", 21: "P5", 22: "P7", 23: "P9", 24: "PO7",
    25: "PO3", 26: "O1", 27: "Iz", 28: "Oz", 29: "POz", 30: "Pz", 31: "CPz", 32: "Fpz",
    33: "Fp2", 34: "AF8", 35: "AF4", 36: "AFz", 37: "Fz", 38: "F2", 39: "F4", 40: "F6",
    41: "F8", 42: "FT8", 43: "FC6", 44: "FC4", 45: "FC2", 46: "FCz", 47: "Cz", 48: "C2",
    49: "C4", 50: "C6", 51: "T8", 52: "TP8", 53: "CP6", 54: "CP4", 55: "CP2", 56: "P2",
    57: "P4", 58: "P6", 59: "P8", 60: "P10", 61: "PO8", 62: "PO4", 63: "O2",
}

DTU_NAME_TO_IDX: Dict[str, int] = {name.upper(): idx for idx, name in DTU_SCALP_CHANNELS.items()}

# Target 6-channel hardware montage (exact ordering required across all stages)
TARGET_CHANNELS: List[str] = [
    "FT7",
    "T7",
    "TP7",
    "FT8",
    "T8",
    "TP8",
]

# Interleaved Left-Right representation derived from TARGET_CHANNELS for bilateral pairing:
# (FT7, FT8), (T7, T8), (TP7, TP8)
BILATERAL_PAIRS_6CH = [(0, 3), (1, 4), (2, 5)]

# Reference 8-channel DTU montages for Stage A6 comparison
REFERENCE_8CH_EXPANDED: List[str] = ["T7", "T8", "TP7", "TP8", "CP5", "CP6", "FC5", "FC6"]
REFERENCE_8CH_STRICT: List[str] = ["FT7", "FT8", "T7", "T8", "TP7", "TP8", "P7", "P8"]

MONTAGES: Dict[str, List[str]] = {
    "target_6ch": TARGET_CHANNELS,
    "near_ear_expanded_8ch": REFERENCE_8CH_EXPANDED,
    "near_ear_strict_8ch": REFERENCE_8CH_STRICT,
}


def resolve_channel_indices(available_names: List[str], target_names: List[str]) -> List[int]:
    """
    Resolves exact indices for target_names from a recording's channel list.
    Raises ValueError immediately if any requested channel is missing (never silently substitutes).
    """
    lookup = {str(n).strip().upper(): i for i, n in enumerate(available_names)}
    indices: List[int] = []
    missing: List[str] = []
    for ch in target_names:
        key = ch.strip().upper()
        if key not in lookup:
            missing.append(ch)
        else:
            indices.append(lookup[key])
    if missing:
        raise ValueError(f"Requested electrodes missing from DTU channel list: {missing}")
    return indices
