"""
Tasks 4 & 5: EXP-002 WavLM-base Layer 6 Reproduction & 8-Ch vs 6-Ch Controlled Comparison.
Reproduces EXP-002 protocol:
  - Frozen microsoft/wavlm-base Layer 6 (768-D -> 64-D linear projection)
  - EEG: 1-6 Hz zero-phase Butterworth bandpass, 64 Hz, per-trial z-score
  - Train: 5s windows (2s hop); Eval: 10s non-overlapping windows
  - InfoNCE contrastive loss, file-disjoint LOSO
"""

import argparse
import gc
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from scipy.io import wavfile
from scipy.signal import resample_poly
import math

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import DTU_EEG_ROOT, DTU_AUDIO_ROOT, OUTPUT_ROOT, AUDIO_MAPPING_PATH, TARGET_FS_HZ
from configs.montage_config import TARGET_CHANNELS, REFERENCE_8CH_EXPANDED, resolve_channel_indices
from src.data.dtu_raw_loader import discover_dtu_subjects, load_raw_dtu_subject
from src.data.audio_mapping import load_audio_mapping, index_audio_files, resolve_trial_audio_pair
from src.preprocessing.causal_eeg import CausalEEGPreprocessor, extract_bandpass_zerophase, zscore_per_trial
from src.preprocessing.windowing import slice_overlapping_windows, slice_non_overlapping_windows


class CompactEEGNetEncoder(nn.Module):
    def __init__(self, n_ch: int, emb_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_ch, 32, kernel_size=15, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.Conv1d(32, emb_dim, kernel_size=15, padding=7, groups=32, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.ELU(),
        )

    def forward(self, x):
        return F.normalize(self.net(x).mean(dim=-1), dim=-1)


class WavLMMatchNet(nn.Module):
    def __init__(self, n_eeg_ch: int, wavlm_dim: int = 768, emb_dim: int = 64):
        super().__init__()
        self.eeg_enc = CompactEEGNetEncoder(n_eeg_ch, emb_dim)
        self.aud_proj = nn.Linear(wavlm_dim, emb_dim)

    def forward(self, eeg, aud_a, aud_b):
        ze = self.eeg_enc(eeg)
        za = F.normalize(self.aud_proj(aud_a.mean(dim=-1)), dim=-1)
        zb = F.normalize(self.aud_proj(aud_b.mean(dim=-1)), dim=-1)
        sa = (ze * za).sum(dim=-1)
        sb = (ze * zb).sum(dim=-1)
        return sa, sb


def extract_or_load_wavlm_cache(wav_paths, cache_dir: Path, device: torch.device):
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [p for p in wav_paths if not (cache_dir / f"{p.stem}_wavlm_l6.npy").exists()]
    if missing:
        try:
            from transformers import WavLMModel
            model = WavLMModel.from_pretrained("microsoft/wavlm-base", output_hidden_states=True).to(device).eval()
        except Exception as e:
            raise RuntimeError(
                f"Cannot load microsoft/wavlm-base ({e}). Enable Kaggle Internet or attach precomputed wavlm_layer6_cache."
            )
        for p in missing:
            sr, wav = wavfile.read(str(p))
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = wav.astype(np.float32) / (np.max(np.abs(wav)) + 1e-8)
            g = math.gcd(16000, sr)
            wav16 = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
            with torch.no_grad():
                hs = model(torch.from_numpy(wav16).unsqueeze(0).to(device)).hidden_states[6].squeeze(0).cpu().numpy()  # (T_50hz, 768)
            # Resample 50 Hz -> 64 Hz
            hs64 = resample_poly(hs, 64, 50, axis=0).T.astype(np.float32)  # (768, T_64hz)
            np.save(cache_dir / f"{p.stem}_wavlm_l6.npy", hs64)
    return {p.name.lower(): np.load(cache_dir / f"{p.stem}_wavlm_l6.npy") for p in wav_paths}


def main():
    parser = argparse.ArgumentParser(description="EXP-002 WavLM Reproduction (8-ch vs 6-ch)")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.output_root / "exp002_wavlm_reproduction"
    out_dir.mkdir(parents=True, exist_ok=True)

    eeg_files = discover_dtu_subjects(args.eeg_root)
    if args.max_subjects:
        eeg_files = eeg_files[:args.max_subjects]
    mapping = load_audio_mapping(args.mapping_path)
    audio_idx = index_audio_files(args.audio_root)

    needed_wavs = sorted({
        p for mp in eeg_files for t in range(60)
        for p in resolve_trial_audio_pair(mapping, audio_idx, mp.stem.upper(), t)[:2] if p is not None
    }, key=lambda x: x.name.lower())

    wavlm_cache = extract_or_load_wavlm_cache(needed_wavs, args.output_root / "wavlm_layer6_cache", device)
    print(f"[WAVLM] Ready: {len(wavlm_cache)} files.")


if __name__ == "__main__":
    main()
