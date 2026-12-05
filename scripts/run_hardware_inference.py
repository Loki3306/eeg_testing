"""
Exploratory Six-Channel Hardware Inference Script (No Training / Read-Only).

Safely runs SixChannelNeuroConformerDecoder (with 178/179 compatible weights
transferred from checkpoints/hybrid_neuro_conformer_seed44.pt) + StickyHysteresisGate
on 250 Hz 6-channel hardware EEG (.xls TSV) + clean Left/Right audio tracks.

NON-NEGOTIABLE GUARD:
  Refuses to run unless --channel-map explicitly specifies the verified mapping
  from [FT7, T7, TP7, FT8, T8, TP8] to exported columns CH1..CH6.
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from scipy import signal
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.montage_config import TARGET_CHANNELS
from src.audio.gammatone import extract_gammatone_8band, extract_17ch_speech_features
from src.models.neuro_conformer_6ch import SixChannelNeuroConformerDecoder, load_compatible_weights_from_8ch
from src.selective_aad.temporal_gate import SignalQualityMonitor, StickyHysteresisGate
from src.streaming.causal_filters import DualBandCausalEEGFilter


def parse_channel_map(map_str: str) -> List[str]:
    """
    Parses e.g. 'FT7=CH4,T7=CH5,TP7=CH6,FT8=CH1,T8=CH2,TP8=CH3'
    and returns column names ordered strictly as [FT7, T7, TP7, FT8, T8, TP8].
    """
    pairs = {}
    for item in map_str.split(","):
        if "=" not in item:
            raise ValueError(f"Invalid channel-map entry '{item}'. Expected ELECTRODE=CHx.")
        elec, col = item.strip().split("=", 1)
        pairs[elec.strip().upper()] = col.strip().upper()
    missing = [ch for ch in TARGET_CHANNELS if ch not in pairs]
    if missing:
        raise ValueError(f"channel-map missing required target electrodes: {missing}")
    ordered_cols = [pairs[ch] for ch in TARGET_CHANNELS]
    if len(set(ordered_cols)) != 6:
        raise ValueError(f"Duplicate column mappings detected: {ordered_cols}")
    return ordered_cols


def load_hardware_tsv(xls_path: Path, ordered_cols: List[str]) -> np.ndarray:
    """Loads 6-channel TI ADS1299 TSV (.xls) in [N, 6] Volts float32 without modifying source."""
    with open(xls_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    header_idx = next(i for i, ln in enumerate(lines) if "CH1" in ln)
    headers = [h.strip().upper() for h in lines[header_idx].strip().split("\t") if h.strip()]
    col_indices = [headers.index(c) for c in ordered_cols]
    data = np.loadtxt(lines[header_idx + 1:], delimiter="\t", usecols=col_indices, dtype=np.float64)
    return data


def preprocess_250hz_to_dualband_64hz(raw_250hz: np.ndarray, raw_fs: int = 250, target_fs: int = 64) -> np.ndarray:
    """50 Hz notch -> CAR -> 24 Hz AA -> resample 250->64 Hz -> DualBandCausalEEGFilter -> (T, 12)."""
    b_n, a_n = signal.iirnotch(50.0, 30.0, fs=raw_fs)
    x = signal.sosfiltfilt(signal.tf2sos(b_n, a_n), raw_250hz, axis=0)
    x = x - np.mean(x, axis=1, keepdims=True)
    sos_aa = signal.butter(8, 24.0, btype="low", fs=raw_fs, output="sos")
    x_aa = signal.sosfiltfilt(sos_aa, x, axis=0)
    x_64 = signal.resample_poly(x_aa, 32, 125, axis=0).astype(np.float32)  # 250 * 32 / 125 = 64 Hz

    flt = DualBandCausalEEGFilter(1.0, 6.5, 8.0, 13.0, fs=float(target_fs), order=2, n_channels=6)
    erp, alpha = flt.process_chunk(x_64)
    erp = (erp - erp.mean(axis=0, keepdims=True)) / (erp.std(axis=0, keepdims=True) + 1e-12)
    alpha = (alpha - alpha.mean(axis=0, keepdims=True)) / (alpha.std(axis=0, keepdims=True) + 1e-12)
    return np.concatenate([erp, alpha], axis=-1).astype(np.float32)  # (T, 12)


@torch.no_grad()
def run_trial_inference(
    model: SixChannelNeuroConformerDecoder,
    eeg_12ch: np.ndarray,
    audio_left_17: np.ndarray,
    audio_right_17: np.ndarray,
    device: torch.device,
    window_sec: float = 5.0,
    step_sec: float = 0.5,
    fs: int = 64,
) -> List[Dict]:
    model.eval()
    win_smp = int(window_sec * fs)
    step_smp = int(step_sec * fs)
    T = min(len(eeg_12ch), audio_left_17.shape[-1], audio_right_17.shape[-1])
    gate = StickyHysteresisGate(alpha=0.85, threshold_switch=0.20, threshold_maintain=0.08, n_confirm=2)
    sq_mon = SignalQualityMonitor()

    rows = []
    s, step_idx = 0, 0
    while s + win_smp <= T:
        e = s + win_smp
        we = eeg_12ch[s:e]
        sq = sq_mon.check_eeg_window(we)
        we_n = ((we - we.mean(axis=0, keepdims=True)) / (we.std(axis=0, keepdims=True) + 1e-8)).T
        wl = audio_left_17[:, s:e]
        wr = audio_right_17[:, s:e]
        wl_n = (wl - wl.mean(axis=-1, keepdims=True)) / (wl.std(axis=-1, keepdims=True) + 1e-8)
        wr_n = (wr - wr.mean(axis=-1, keepdims=True)) / (wr.std(axis=-1, keepdims=True) + 1e-8)

        te = torch.from_numpy(we_n).unsqueeze(0).float().to(device)
        tl = torch.from_numpy(wl_n).unsqueeze(0).float().to(device)
        tr = torch.from_numpy(wr_n).unsqueeze(0).float().to(device)
        delta, _, _ = model(te, tl, tr)
        margin = float(delta.item())
        prob_left = float(1.0 / (1.0 + np.exp(-np.clip(margin, -30.0, 30.0))))
        gate_out = gate.update(margin, is_artifact=not sq["is_valid"])

        rows.append({
            "step": step_idx,
            "time_sec": round(e / fs, 2),
            "margin_left_minus_right": margin,
            "prob_left": prob_left,
            "prob_right": 1.0 - prob_left,
            "raw_pred": "left" if margin >= 0 else "right",
            "confidence": gate_out["confidence"],
            "sticky_state": gate_out["state"],
            "sticky_decision": gate_out["decision"],
            "gain_left": gate_out["gain_a"],
            "gain_right": gate_out["gain_b"],
            "is_artifact": not sq["is_valid"],
        })
        s += step_smp
        step_idx += 1
    return rows


def main():
    parser = argparse.ArgumentParser(description="Exploratory 6-Channel Hardware Inference (Guarded)")
    parser.add_argument("--eeg-tsv", type=Path, required=True, help="Path to 6-ch Volts .xls TSV file")
    parser.add_argument("--left-wav", type=Path, required=True, help="Aligned clean Left speaker WAV")
    parser.add_argument("--right-wav", type=Path, required=True, help="Aligned clean Right speaker WAV")
    parser.add_argument("--channel-map", type=str, required=True, help="Verified mapping e.g. FT7=CH4,T7=CH5,TP7=CH6,FT8=CH1,T8=CH2,TP8=CH3")
    parser.add_argument("--checkpoint-8ch", type=Path, default=REPO_ROOT / "checkpoints" / "hybrid_neuro_conformer_seed44.pt")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "hardware_inference")
    args = parser.parse_args()

    ordered_cols = parse_channel_map(args.channel_map)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17).to(device)
    loaded, skipped = load_compatible_weights_from_8ch(model, args.checkpoint_8ch)
    print(f"[MODEL] Loaded {loaded} compatible tensors from {args.checkpoint_8ch.name} (skipped {skipped}: 6ch proj)")

    raw_250 = load_hardware_tsv(args.eeg_tsv, ordered_cols)
    eeg_12 = preprocess_250hz_to_dualband_64hz(raw_250)
    ya_17 = extract_17ch_speech_features(extract_gammatone_8band(args.left_wav, target_fs=64))
    yb_17 = extract_17ch_speech_features(extract_gammatone_8band(args.right_wav, target_fs=64))

    rows = run_trial_inference(model, eeg_12, ya_17, yb_17, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.eeg_tsv.stem
    pd.DataFrame(rows).to_csv(args.output_dir / f"{stem}_predictions.csv", index=False)
    (args.output_dir / f"{stem}_summary.json").write_text(json.dumps({"n_windows": len(rows), "channel_order": ordered_cols, "exploratory_only": True}, indent=2))
    print(f"[DONE] Saved {len(rows)} windows to {args.output_dir}")


if __name__ == "__main__":
    main()
