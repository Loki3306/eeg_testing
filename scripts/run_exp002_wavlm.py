"""
Tasks 4 & 5: Exact Historical EXP-002 WavLM-base Layer 6 Reproduction & 8-Ch vs 6-Ch Comparison.

Faithfully reproduces historical EXP-002 (extract_wavlm_features.py + matchnet.py + msca_eeg_encoder.py / eegnet.py):
  - Audio: Frozen microsoft/wavlm-base Layer 6 via AutoFeatureExtractor (16kHz -> 50Hz -> 64Hz polyphase)
  - Audio Bottleneck: Conv1d(768->256, k=1) -> ChannelLayerNorm -> GELU -> Dropout(0.3) -> Conv1d(256->64, k=1) -> ChannelLayerNorm
  - EEG Preprocessing: 64 Hz continuous CAR + EOG regression, 1-6 Hz zero-phase Butterworth bandpass (filtfilt), per-trial z-score
  - EEG Encoders supported: 'msca' (EXP-002 spec) and 'eegnet' (MatchNet default)
  - Objectives supported: 'infonce' (EXP-002 spec) and 'contrastive' (margin=0.1)
  - Split: Strict file-disjoint LOSO (holds out story5 & story6 WAVs for test so train_wavs ∩ test_wavs = ∅) or standard LOSO
  - Evaluates 3 montages (hist_exp002_8ch, near_ear_expanded_8ch, target_6ch) across 2s/5s/10s/20s + 1s-accumulated + 5 negative controls.

GPU/CPU Maximized for Kaggle:
  - Parallel multi-core CPU preprocessing (joblib across vCPUs).
  - Zero-copy GPU-resident tensor banks (~610 MB FP16 WavLM bank + ~110 MB FP32 EEG bank in 15 GB VRAM) eliminating DataLoader bottleneck.
"""

import argparse
import gc
import json
import math
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Set, Tuple
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.dataset_config import DTU_EEG_ROOT, DTU_AUDIO_ROOT, OUTPUT_ROOT, AUDIO_MAPPING_PATH, TARGET_FS_HZ
from configs.montage_config import TARGET_CHANNELS, REFERENCE_8CH_EXPANDED, DTU_SCALP_CHANNELS, resolve_channel_indices
from src.data.dtu_raw_loader import discover_dtu_subjects, load_raw_dtu_subject
from src.data.audio_mapping import load_audio_mapping, index_audio_files, resolve_trial_audio_pair
from src.preprocessing.causal_eeg import CausalEEGPreprocessor, extract_bandpass_zerophase, zscore_per_trial
from src.evaluation.metrics import subject_summary_stats, paired_montage_comparison

# Historical EXP-002 default_wearable indices [0, 33, 6, 41, 22, 59, 15, 52] -> [Fp1, Fp2, F7, F8, P7, P8, TP7, TP8]
HISTORICAL_EXP002_8CH = [DTU_SCALP_CHANNELS[i] for i in [0, 33, 6, 41, 22, 59, 15, 52]]


# ─── Exact Historical Models (matchnet.py, eegnet.py, msca_eeg_encoder.py) ────

class ChannelLayerNorm(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class HistoricalEEGNet(nn.Module):
    def __init__(self, in_channels: int = 8, latent_dim: int = 64, F1: int = 8, D: int = 2, F2: int = 16, kernel_length: int = 64):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (in_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.output_proj = nn.Conv1d(F2, latent_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_len = x.shape[-1]
        h = self.block2(self.block1(x.unsqueeze(1))).squeeze(2)
        return self.output_proj(h)[..., :orig_len]


class SincConv1dBiologic(nn.Module):
    def __init__(self, sample_rate: float = 64.0, kernel_size: int = 31):
        super().__init__()
        self.out_channels = 8
        self.kernel_size = kernel_size if kernel_size % 2 != 0 else kernel_size + 1
        self.sample_rate = sample_rate
        self.nyquist = sample_rate / 2.0
        f1_init = torch.tensor([0.5, 2.0, 4.0, 6.0, 8.0, 10.5, 13.0, 20.0])
        f2_init = torch.tensor([2.0, 4.0, 6.0, 8.0, 10.5, 13.0, 20.0, 30.0])
        band_init = f2_init - f1_init
        self.min_low_hz, self.min_band_hz = 0.1, 1.0
        f1_n = torch.clamp((f1_init - self.min_low_hz) / (self.nyquist - self.min_low_hz - self.min_band_hz + 1e-6), 1e-4, 1 - 1e-4)
        b_n = torch.clamp((band_init - self.min_band_hz) / (self.nyquist - f1_init - self.min_band_hz + 1e-6), 1e-4, 1 - 1e-4)
        self.f1_raw = nn.Parameter(torch.log(f1_n / (1 - f1_n)))
        self.band_raw = nn.Parameter(torch.log(b_n / (1 - b_n)))
        n = torch.linspace(0, self.kernel_size - 1, self.kernel_size)
        self.register_buffer("window", 0.54 - 0.46 * torch.cos(2 * math.pi * n / (self.kernel_size - 1)))
        self.register_buffer("t_right", torch.linspace(1, (self.kernel_size - 1) / 2, steps=(self.kernel_size - 1) // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute trigonometric sinc bandpass kernels strictly in FP32 to avoid FP16 rounding under AMP
        with torch.amp.autocast("cuda", enabled=False):
            x32 = x.float()
            f1 = self.min_low_hz + (self.nyquist - self.min_low_hz - self.min_band_hz) * torch.sigmoid(self.f1_raw)
            band = self.min_band_hz + (self.nyquist - f1 - self.min_band_hz) * torch.sigmoid(self.band_raw)
            f1_n, f2_n, b_n = f1 / self.sample_rate, (f1 + band) / self.sample_rate, band / self.sample_rate
            t = self.t_right.view(1, -1)
            bp_r = (torch.sin(2 * math.pi * f2_n.view(-1, 1) * t) - torch.sin(2 * math.pi * f1_n.view(-1, 1) * t)) / (math.pi * t)
            bp = torch.cat([torch.flip(bp_r, dims=[1]), 2 * b_n.view(-1, 1), bp_r], dim=1) * self.window.view(1, -1)
            return F.conv2d(x32, bp.view(self.out_channels, 1, 1, self.kernel_size), padding=(0, self.kernel_size // 2))


class HistoricalMSCAEncoder(nn.Module):
    def __init__(self, in_channels: int = 8, latent_dim: int = 64, sample_rate: int = 64, D: int = 2):
        super().__init__()
        self.conv3 = nn.Conv2d(1, 4, (1, 3), padding=(0, 1), bias=False)
        self.conv7 = nn.Conv2d(1, 4, (1, 7), padding=(0, 3), bias=False)
        self.conv15 = nn.Conv2d(1, 4, (1, 15), padding=(0, 7), bias=False)
        self.conv31 = nn.Conv2d(1, 4, (1, 31), padding=(0, 15), bias=False)
        self.spec = SincConv1dBiologic(sample_rate=sample_rate, kernel_size=31)
        self.bn_t = nn.BatchNorm2d(16)
        self.bn_s = nn.BatchNorm2d(8)
        F1 = 24
        self.spatial = nn.Conv2d(F1, F1 * D, (in_channels, 1), groups=F1, bias=False)
        self.bn_sp = nn.BatchNorm2d(F1 * D)
        self.drop1 = nn.Dropout(0.25)
        self.se1 = nn.Linear(F1 * D, (F1 * D) // 4, bias=False)
        self.se2 = nn.Linear((F1 * D) // 4, F1 * D, bias=False)
        self.pw = nn.Conv1d(F1 * D, latent_dim, kernel_size=1, bias=False)
        self.bn_pw = nn.BatchNorm1d(latent_dim)
        self.drop2 = nn.Dropout(0.25)
        enc_layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=4, dim_feedforward=128, dropout=0.2, batch_first=True)
        self.conformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.output_proj = nn.Conv1d(latent_dim, latent_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        x4 = x.unsqueeze(1)
        t_feat = self.bn_t(torch.cat([self.conv3(x4), self.conv7(x4), self.conv15(x4), self.conv31(x4)], dim=1))
        s_feat = self.bn_s(self.spec(x4))
        sp = self.drop1(F.gelu(self.bn_sp(self.spatial(torch.cat([t_feat, s_feat], dim=1))))).squeeze(2)
        w = torch.sigmoid(self.se2(F.relu(self.se1(sp.mean(dim=2))))).unsqueeze(-1)
        h = self.drop2(F.gelu(self.bn_pw(self.pw(sp * w))))
        c = self.conformer(h.transpose(1, 2)).transpose(1, 2)
        out = self.output_proj(c)
        assert out.shape == (B, out.shape[1], T)
        return out


class HistoricalWavLMMatchNet(nn.Module):
    def __init__(self, eeg_model_type: str = "msca", eeg_channels: int = 8, audio_channels: int = 768, latent_dim: int = 64):
        super().__init__()
        if eeg_model_type == "msca":
            self.eeg_encoder = HistoricalMSCAEncoder(in_channels=eeg_channels, latent_dim=latent_dim)
        else:
            self.eeg_encoder = HistoricalEEGNet(in_channels=eeg_channels, latent_dim=latent_dim)
        self.audio_encoder = nn.Sequential(
            nn.Conv1d(audio_channels, 256, kernel_size=1),
            ChannelLayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Conv1d(256, latent_dim, kernel_size=1),
            ChannelLayerNorm(latent_dim),
        )

    def forward(self, eeg: torch.Tensor, audio_a: torch.Tensor, audio_b: torch.Tensor):
        return self.eeg_encoder(eeg), self.audio_encoder(audio_a), self.audio_encoder(audio_b)


def infonce_loss(z_eeg: torch.Tensor, z_a: torch.Tensor, z_b: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    B, D, T = z_eeg.shape
    ze = F.normalize(z_eeg.float(), dim=1)
    za = F.normalize(z_a.float(), dim=1)
    zb = F.normalize(z_b.float(), dim=1)
    sim_a = torch.einsum("bdt,cdt->bc", ze, za) / T
    sim_b = torch.einsum("bdt,cdt->bc", ze, zb) / T
    logits = torch.cat([sim_a, sim_b], dim=1) / temperature
    labels = torch.arange(B, device=z_eeg.device)
    return F.cross_entropy(logits, labels)


def contrastive_margin_loss(z_eeg: torch.Tensor, z_a: torch.Tensor, z_b: torch.Tensor, margin: float = 0.1) -> torch.Tensor:
    sa = F.cosine_similarity(z_eeg.float(), z_a.float(), dim=1).mean(dim=1)
    sb = F.cosine_similarity(z_eeg.float(), z_b.float(), dim=1).mean(dim=1)
    return F.relu(margin - (sa - sb)).mean()


def pearson_corr_batch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    xc = x - x.mean(dim=1, keepdim=True)
    yc = y - y.mean(dim=1, keepdim=True)
    num = (xc * yc).sum(dim=1)
    den = torch.sqrt((xc ** 2).sum(dim=1) * (yc ** 2).sum(dim=1) + 1e-8)
    return (num / den).mean(dim=1)


# ─── WavLM Feature Cache (AutoFeatureExtractor + Layer 6 matching commit 9f20fc6) ─

def extract_or_load_wavlm_af_cache(wav_paths: List[Path], cache_dir: Path, device: torch.device) -> Dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [p for p in wav_paths if not (cache_dir / f"{p.stem}_af_l6.npy").exists()]
    if missing:
        from transformers import AutoFeatureExtractor, WavLMModel
        t0 = time.time()
        print(f"[WAVLM] Extracting AutoFeatureExtractor + Layer 6 for {len(missing)} WAV files on {device}...")
        processor = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base")
        model = WavLMModel.from_pretrained("microsoft/wavlm-base").to(device).eval()
        for p in missing:
            sr, wav = wavfile.read(str(p))
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = wav.astype(np.float32)
            g = math.gcd(16000, sr)
            wav16 = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
            inputs = processor(wav16, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(inputs.input_values.to(device), output_hidden_states=True)
                hs = out.hidden_states[6].squeeze(0).float().cpu().numpy().T  # (768, T_50hz)
            # Polyphase resample 50 Hz -> 64 Hz (up=32, down=25)
            hs64 = resample_poly(hs, 32, 25, axis=-1)
            # Per-file z-score across time matching train_matchnet_wavlm.py lines 122-123, stored in float16 (~3MB/file)
            hs64 = (hs64 - hs64.mean(axis=-1, keepdims=True)) / (hs64.std(axis=-1, keepdims=True) + 1e-8)
            np.save(cache_dir / f"{p.stem}_af_l6.npy", hs64.astype(np.float16))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[WAVLM] Cached {len(missing)} WAV files in {time.time() - t0:.1f}s.")
    return {p.name.lower(): np.load(cache_dir / f"{p.stem}_af_l6.npy") for p in wav_paths}


def build_gpu_audio_bank(audio_dict: Dict[str, np.ndarray], device: torch.device) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Packs 124 unique WavLM FP16 arrays into a contiguous (N_wav, T_max, 768) GPU tensor (~610 MB VRAM)."""
    names = sorted(audio_dict.keys())
    wav_to_id = {n: i for i, n in enumerate(names)}
    max_len = max(arr.shape[1] for arr in audio_dict.values())
    bank_np = np.zeros((len(names), max_len, 768), dtype=np.float16)
    for i, n in enumerate(names):
        arr = audio_dict[n]  # (768, L)
        bank_np[i, :arr.shape[1], :] = arr.T
    return torch.from_numpy(bank_np).to(device), wav_to_id


def build_window_tensors(trials: List[Dict], win_smp: int, hop_smp: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gids, aids, bids, starts = [], [], [], []
    for tr in trials:
        L = tr["min_len"]
        s = 0
        while s + win_smp <= L:
            gids.append(tr["gid"])
            aids.append(tr["aid"])
            bids.append(tr["bid"])
            starts.append(s)
            s += hop_smp
    return (
        torch.tensor(gids, dtype=torch.long, device=device),
        torch.tensor(aids, dtype=torch.long, device=device),
        torch.tensor(bids, dtype=torch.long, device=device),
        torch.tensor(starts, dtype=torch.long, device=device),
    )


def gather_gpu_batch(
    eeg_bank: torch.Tensor,
    audio_bank: torch.Tensor,
    gids: torch.Tensor,
    aids: torch.Tensor,
    bids: torch.Tensor,
    starts: torch.Tensor,
    t_off: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy GPU gather returning (B, C, W) EEG and (B, 768, W) WavLM audio in FP32."""
    t_idx = starts.unsqueeze(1) + t_off  # (B, W)
    bx = eeg_bank[gids.unsqueeze(1), t_idx].transpose(1, 2).contiguous()
    ba = audio_bank[aids.unsqueeze(1), t_idx].transpose(1, 2).float()
    bb = audio_bank[bids.unsqueeze(1), t_idx].transpose(1, 2).float()
    return bx, ba, bb


@torch.no_grad()
def eval_gpu_windows(
    model: nn.Module,
    eeg_bank: torch.Tensor,
    audio_bank: torch.Tensor,
    trials: List[Dict],
    win_sec: int,
    device: torch.device,
    mode: str = "true",
    metric: str = "cosine",
    seed: int = 44,
    return_records: bool = False,
    subject: str = "",
    montage: str = "",
):
    model.eval()
    win_smp = win_sec * 64
    if not trials:
        return (0.5, []) if return_records else 0.5

    # Trial-level mismatched audio permutation strictly within the held-out subject
    eval_trials = trials
    if mode == "mismatched_trial" and len(trials) > 1:
        rng_tr = np.random.default_rng(seed + 999)
        perm = rng_tr.permutation(len(trials))
        while np.any(perm == np.arange(len(trials))):
            perm = rng_tr.permutation(len(trials))
        assert not np.any(perm == np.arange(len(trials))), "mismatched_trial must not self-match!"
        eval_trials = []
        for i, tr in enumerate(trials):
            other = trials[int(perm[i])]
            eval_trials.append({
                "gid": tr["gid"],
                "aid": other["aid"],
                "bid": other["bid"],
                "fa": other["fa"],
                "fb": other["fb"],
                "trial_index": tr.get("trial_index", i),
                "min_len": min(tr["min_len"], other["min_len"]),
            })

    gids, aids, bids, starts = build_window_tensors(eval_trials, win_smp, win_smp, device)
    if len(gids) == 0:
        return (0.5, []) if return_records else 0.5

    win_meta = []
    if return_records:
        for ti, tr in enumerate(eval_trials):
            L = tr["min_len"]
            s, wi = 0, 0
            while s + win_smp <= L:
                win_meta.append((tr.get("trial_index", ti), wi, tr.get("fa", ""), tr.get("fb", "")))
                s += win_smp
                wi += 1

    t_off = torch.arange(win_smp, device=device).unsqueeze(0)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    correct, total = 0.0, 0
    records = []
    meta_idx = 0
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for i in range(0, len(gids), 256):
            sl = slice(i, i + 256)
            bx, ba, bb = gather_gpu_batch(eeg_bank, audio_bank, gids[sl], aids[sl], bids[sl], starts[sl], t_off)
            if mode == "zero_eeg":
                bx = torch.zeros_like(bx)
                assert torch.all(bx == 0), "zero_eeg failed: nonzero input!"
            elif mode == "swap_ab":
                ba, bb = bb, ba
            elif mode == "shuffled_eeg_time":
                bx_orig = bx.clone()
                perm_t = torch.randperm(bx.shape[-1], generator=gen, device=device)
                bx = bx[..., perm_t]
                if bx.shape[-1] > 4 and bx_orig.abs().sum() > 0:
                    assert not torch.equal(bx, bx_orig), "shuffled_eeg_time did not alter input!"
                    assert torch.allclose(bx.mean(), bx_orig.mean(), atol=1e-4)
            elif mode == "shuffled_audio_time":
                perm_t = torch.randperm(ba.shape[-1], generator=gen, device=device)
                ba = ba[..., perm_t]
                bb = bb[..., perm_t]
            elif mode == "permuted_channels":
                perm_c = torch.randperm(bx.shape[1], generator=gen, device=device)
                bx = bx[:, perm_c, :]

            ze, za, zb = model(bx, ba, bb)
            if metric == "pearson":
                sa = pearson_corr_batch(ze.float(), za.float()).cpu().numpy()
                sb = pearson_corr_batch(ze.float(), zb.float()).cpu().numpy()
            else:
                sa = F.cosine_similarity(ze.float(), za.float(), dim=1).mean(dim=1).cpu().numpy()
                sb = F.cosine_similarity(ze.float(), zb.float(), dim=1).mean(dim=1).cpu().numpy()

            ze_n = ze.float().norm(dim=1).mean(dim=1).cpu().numpy()
            za_n = za.float().norm(dim=1).mean(dim=1).cpu().numpy()
            zb_n = zb.float().norm(dim=1).mean(dim=1).cpu().numpy()

            for k, (r1, r2) in enumerate(zip(sa, sb)):
                f1, f2 = float(r1), float(r2)
                is_tie = abs(f1 - f2) < 1e-12
                c_val = 0.5 if is_tie else float(f1 > f2)
                correct += c_val
                total += 1
                if return_records:
                    t_idx, w_idx, fa_name, fb_name = win_meta[meta_idx]
                    records.append({
                        "subject": subject,
                        "montage": montage,
                        "mode": mode,
                        "win_sec": win_sec,
                        "trial_index": t_idx,
                        "win_idx": w_idx,
                        "fa": fa_name,
                        "fb": fb_name,
                        "sa": f1,
                        "sb": f2,
                        "diff": f1 - f2,
                        "pred_attended": 1 if f1 > f2 else (0 if f2 > f1 else -1),
                        "correct": c_val,
                        "tie": int(is_tie),
                        "ze_norm": float(ze_n[k]),
                        "za_norm": float(za_n[k]),
                        "zb_norm": float(zb_n[k]),
                    })
                    meta_idx += 1
    acc = correct / max(total, 1)
    return (acc, records) if return_records else acc


@torch.no_grad()
def eval_1s_accumulated(
    model: nn.Module,
    eeg_bank: torch.Tensor,
    audio_bank: torch.Tensor,
    trials: List[Dict],
    device: torch.device,
    target_windows: Tuple[int, ...] = (10, 20),
) -> Dict[int, float]:
    """Historical MatchNet 1s-subwindow evidence accumulation (evaluate_evidence_aggregation)."""
    model.eval()
    t_off = torch.arange(64, device=device).unsqueeze(0)
    trial_diffs: List[np.ndarray] = []
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for tr in trials:
            n_1s = tr["min_len"] // 64
            if n_1s == 0:
                continue
            starts = torch.arange(n_1s, device=device) * 64
            gids = torch.full((n_1s,), tr["gid"], dtype=torch.long, device=device)
            aids = torch.full((n_1s,), tr["aid"], dtype=torch.long, device=device)
            bids = torch.full((n_1s,), tr["bid"], dtype=torch.long, device=device)
            bx, ba, bb = gather_gpu_batch(eeg_bank, audio_bank, gids, aids, bids, starts, t_off)
            ze, za, zb = model(bx, ba, bb)
            sa = pearson_corr_batch(ze.float(), za.float())
            sb = pearson_corr_batch(ze.float(), zb.float())
            trial_diffs.append((sa - sb).cpu().numpy())

    out = {}
    for w in target_windows:
        c, tot = 0.0, 0
        for d in trial_diffs:
            s = 0
            while s + w <= len(d):
                blk = float(d[s:s + w].sum())
                c += 0.5 if abs(blk) < 1e-12 else float(blk > 0.0)
                tot += 1
                s += w
        out[w] = c / max(tot, 1)
    return out


def run_montage_loso(
    montage_name: str,
    subj_trials: Dict[str, List[Dict]],
    audio_bank: torch.Tensor,
    wav_to_id: Dict[str, int],
    eeg_model: str,
    loss_type: str,
    split_mode: str,
    epochs: int,
    batch_size: int,
    device: torch.device,
    run_subjects: Set[str] = None,
    pred_dir: Path = None,
) -> pd.DataFrame:
    subjects = sorted(subj_trials.keys(), key=lambda s: int(s[1:]))
    all_trials_flat = [tr for s in subjects for tr in subj_trials[s]]
    n_ch = all_trials_flat[0]["eeg"].shape[0]
    max_eeg_len = max(tr["min_len"] for tr in all_trials_flat)

    eeg_bank_np = np.zeros((len(all_trials_flat), max_eeg_len, n_ch), dtype=np.float32)
    indexed_subj_trials: Dict[str, List[Dict]] = {s: [] for s in subjects}
    gid = 0
    for s in subjects:
        for tr in subj_trials[s]:
            L = tr["min_len"]
            eeg_bank_np[gid, :L, :] = tr["eeg"][:, :L].T
            indexed_subj_trials[s].append({
                "gid": gid,
                "aid": wav_to_id[tr["fa"]],
                "bid": wav_to_id[tr["fb"]],
                "fa": tr["fa"],
                "fb": tr["fb"],
                "min_len": L,
            })
            gid += 1
    eeg_bank = torch.from_numpy(eeg_bank_np).to(device)
    del eeg_bank_np

    t_off_train = torch.arange(5 * 64, device=device).unsqueeze(0)
    rows = []

    for fi, te_subj in enumerate(subjects):
        if run_subjects and te_subj not in run_subjects:
            continue
        t_fold = time.time()
        torch.manual_seed(44 + fi)
        np.random.seed(44 + fi)

        if split_mode == "file_disjoint_story56":
            held = ("story5", "story6")
            te_list = [t for t in indexed_subj_trials[te_subj] if any(st in t["fa"] or st in t["fb"] for st in held)]
            test_wavs: Set[str] = {t["fa"] for t in te_list} | {t["fb"] for t in te_list}
        elif split_mode == "symmetric_file_disjoint":
            held = ("story1", "story4")
            te_list = [
                t for t in indexed_subj_trials[te_subj]
                if any(st in t["fa"] for st in held) and any(st in t["fb"] for st in held)
            ]
            test_wavs = {t["fa"] for t in te_list} | {t["fb"] for t in te_list}
        else:
            te_list = indexed_subj_trials[te_subj]
            test_wavs = set()

        tr_list, va_list = [], []
        for s in subjects:
            if s == te_subj:
                continue
            cand = [t for t in indexed_subj_trials[s] if t["fa"] not in test_wavs and t["fb"] not in test_wavs]
            rng = np.random.default_rng(42)
            idx = rng.permutation(len(cand))
            n_val = max(1, int(0.1 * len(cand)))
            for k in idx[:n_val]:
                va_list.append(cand[k])
            for k in idx[n_val:]:
                tr_list.append(cand[k])

        tr_wavs = {t["fa"] for t in tr_list} | {t["fb"] for t in tr_list} | {t["fa"] for t in va_list} | {t["fb"] for t in va_list}
        if split_mode != "standard_loso":
            assert tr_wavs.isdisjoint(test_wavs), f"File leakage detected in {te_subj}!"

        n_unseen_a = sum(t["fa"] not in tr_wavs for t in te_list)
        n_unseen_b = sum(t["fb"] not in tr_wavs for t in te_list)
        n_mar_a = sum("marianne" in t["fa"] for t in te_list)
        print(
            f"  [SPLIT {te_subj}] mode={split_mode} | te_trials={len(te_list)} (unseen_wavA={n_unseen_a}/{len(te_list)}, "
            f"unseen_wavB={n_unseen_b}/{len(te_list)}, marianne_wavA={n_mar_a}/{len(te_list)}) | "
            f"tr_trials={len(tr_list)} | va_trials={len(va_list)}"
        )

        gids_tr, aids_tr, bids_tr, starts_tr = build_window_tensors(tr_list, 5 * 64, 2 * 64, device)
        n_chunks = len(gids_tr)

        model = HistoricalWavLMMatchNet(eeg_model_type=eeg_model, eeg_channels=n_ch).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_val, best_w, no_imp = -1.0, deepcopy(model.state_dict()), 0
        gen = torch.Generator(device=device)
        gen.manual_seed(44 + fi)

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_chunks, generator=gen, device=device)
            for b0 in range(0, n_chunks - batch_size + 1, batch_size):
                sel = perm[b0:b0 + batch_size]
                bx, ba, bb = gather_gpu_batch(eeg_bank, audio_bank, gids_tr[sel], aids_tr[sel], bids_tr[sel], starts_tr[sel], t_off_train)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    ze, za, zb = model(bx, ba, bb)
                    loss = infonce_loss(ze, za, zb, 0.1) if loss_type == "infonce" else contrastive_margin_loss(ze, za, zb, 0.1)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

            va_acc = eval_gpu_windows(model, eeg_bank, audio_bank, va_list, win_sec=10, device=device, mode="true", metric="cosine")
            if va_acc > best_val:
                best_val, best_w, no_imp = va_acc, deepcopy(model.state_dict()), 0
            else:
                no_imp += 1
                if no_imp >= 5:
                    break

        model.load_state_dict(best_w)
        acc_2s = eval_gpu_windows(model, eeg_bank, audio_bank, te_list, win_sec=2, device=device, mode="true", metric="cosine")
        acc_5s = eval_gpu_windows(model, eeg_bank, audio_bank, te_list, win_sec=5, device=device, mode="true", metric="cosine")
        acc_10s, rec_true = eval_gpu_windows(model, eeg_bank, audio_bank, te_list, win_sec=10, device=device, mode="true", metric="cosine", return_records=True, subject=te_subj, montage=montage_name)
        acc_10s_pearson = eval_gpu_windows(model, eeg_bank, audio_bank, te_list, win_sec=10, device=device, mode="true", metric="pearson")
        acc_20s = eval_gpu_windows(model, eeg_bank, audio_bank, te_list, win_sec=20, device=device, mode="true", metric="cosine")
        accum = eval_1s_accumulated(model, eeg_bank, audio_bank, te_list, device=device, target_windows=(10, 20))

        shuf_eeg, rec_shuf = eval_gpu_windows(model, eeg_bank, audio_bank, te_list, win_sec=10, device=device, mode="shuffled_eeg_time", seed=44 + fi, return_records=True, subject=te_subj, montage=montage_name)
        shuf_aud, rec_saud = eval_gpu_windows(model, eeg_bank, audio_bank, te_list, win_sec=10, device=device, mode="shuffled_audio_time", seed=44 + fi, return_records=True, subject=te_subj, montage=montage_name)
        mismatch, rec_mm = eval_gpu_windows(model, eeg_bank, audio_bank, te_list, win_sec=10, device=device, mode="mismatched_trial", seed=44 + fi, return_records=True, subject=te_subj, montage=montage_name)
        perm_ch, rec_pch = eval_gpu_windows(model, eeg_bank, audio_bank, te_list, win_sec=10, device=device, mode="permuted_channels", seed=44 + fi, return_records=True, subject=te_subj, montage=montage_name)
        zero_eeg, rec_zero = eval_gpu_windows(model, eeg_bank, audio_bank, te_list, win_sec=10, device=device, mode="zero_eeg", seed=44 + fi, return_records=True, subject=te_subj, montage=montage_name)
        swap_ab, rec_swap = eval_gpu_windows(model, eeg_bank, audio_bank, te_list, win_sec=10, device=device, mode="swap_ab", seed=44 + fi, return_records=True, subject=te_subj, montage=montage_name)

        if pred_dir is not None:
            pred_dir.mkdir(parents=True, exist_ok=True)
            all_recs = rec_true + rec_shuf + rec_saud + rec_mm + rec_pch + rec_zero + rec_swap
            pd.DataFrame(all_recs).to_csv(pred_dir / f"raw_predictions_{montage_name}_{te_subj}.csv", index=False)

        def _bias_str(recs):
            d = [r["diff"] for r in recs]
            sa_m = float(np.mean([r["sa"] for r in recs]))
            sb_m = float(np.mean([r["sb"] for r in recs]))
            zn = float(np.mean([r["ze_norm"] for r in recs]))
            return f"sa={sa_m:+.4f}, sb={sb_m:+.4f}, diff={np.mean(d):+.4f}, ||ze||={zn:.3f}"

        print(f"    [BIAS {te_subj}] true:     {_bias_str(rec_true)}")
        print(f"    [BIAS {te_subj}] zero_eeg: {_bias_str(rec_zero)}")
        print(f"    [BIAS {te_subj}] shuf_eeg: {_bias_str(rec_shuf)}")
        print(f"    [BIAS {te_subj}] mismatch: {_bias_str(rec_mm)}")

        dt = time.time() - t_fold
        print(
            f"  [{montage_name}] {te_subj:3s} ({dt:4.1f}s): 2s={acc_2s*100:5.2f}% | 5s={acc_5s*100:5.2f}% | "
            f"10s={acc_10s*100:5.2f}% (accum1s={accum[10]*100:5.2f}%) | 20s={acc_20s*100:5.2f}% | "
            f"shufEEG={shuf_eeg*100:5.2f}% | mismatch={mismatch*100:5.2f}% | zeroEEG={zero_eeg*100:5.2f}% | swapAB={swap_ab*100:5.2f}%"
        )
        rows.append({
            "subject": te_subj,
            "val_10s": best_val,
            "acc_2s": acc_2s,
            "acc_5s": acc_5s,
            "acc_10s": acc_10s,
            "acc_10s_pearson": acc_10s_pearson,
            "acc_10s_accum1s": accum[10],
            "acc_20s": acc_20s,
            "acc_20s_accum1s": accum[20],
            "shuf_eeg_10s": shuf_eeg,
            "shuf_aud_10s": shuf_aud,
            "mismatched_trial_10s": mismatch,
            "permuted_ch_10s": perm_ch,
            "zero_eeg_10s": zero_eeg,
            "swap_ab_10s": swap_ab,
            "unseen_wavA_frac": n_unseen_a / max(len(te_list), 1),
            "unseen_wavB_frac": n_unseen_b / max(len(te_list), 1),
            "marianne_wavA_frac": n_mar_a / max(len(te_list), 1),
            "n_test_trials": len(te_list),
            "n_train_chunks": n_chunks,
        })

    del eeg_bank
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="EXP-002 WavLM Reproduction & 8-Ch vs 6-Ch Controlled Evaluation")
    parser.add_argument("--eeg-root", type=Path, default=DTU_EEG_ROOT)
    parser.add_argument("--audio-root", type=Path, default=DTU_AUDIO_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=AUDIO_MAPPING_PATH)
    parser.add_argument("--eeg-model", type=str, default="msca", choices=["msca", "eegnet"])
    parser.add_argument("--loss", type=str, default="infonce", choices=["infonce", "contrastive"])
    parser.add_argument("--split-mode", type=str, default="symmetric_file_disjoint", choices=["file_disjoint_story56", "symmetric_file_disjoint", "standard_loso"])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--subjects", type=str, nargs="+", default=None, help="Optional subset of subjects to evaluate (e.g. S1)")
    parser.add_argument("--montages", type=str, nargs="+", default=None, choices=["hist_exp002_8ch", "near_ear_expanded_8ch", "target_6ch"])
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"[GPU] Using {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB VRAM)")

    tag = f"{args.eeg_model}_{args.loss}_{args.split_mode}"
    out_dir = args.output_root / "exp002_wavlm_reproduction" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    eeg_files = discover_dtu_subjects(args.eeg_root)
    mapping = load_audio_mapping(args.mapping_path)
    audio_idx = index_audio_files(args.audio_root)

    needed_wavs = sorted({
        p for mp in eeg_files for t in range(60)
        for p in resolve_trial_audio_pair(mapping, audio_idx, mp.stem.upper(), t)[:2] if p is not None
    }, key=lambda x: x.name.lower())

    audio_dict = extract_or_load_wavlm_af_cache(needed_wavs, args.output_root / "wavlm_layer6_af_cache", device)
    audio_bank, wav_to_id = build_gpu_audio_bank(audio_dict, device)
    audio_lens = {k: v.shape[1] for k, v in audio_dict.items()}
    del audio_dict
    gc.collect()

    all_montages = {
        "hist_exp002_8ch": HISTORICAL_EXP002_8CH,
        "near_ear_expanded_8ch": REFERENCE_8CH_EXPANDED,
        "target_6ch": TARGET_CHANNELS,
    }
    montages = {k: all_montages[k] for k in args.montages} if args.montages else all_montages
    data_by_m: Dict[str, Dict[str, List[Dict]]] = {m: {} for m in montages}

    def _prep(mp: Path):
        raw = load_raw_dtu_subject(mp)
        scalp_names = [raw.channel_names[i] for i in raw.scalp_indices]
        res_idx = {m: resolve_channel_indices(scalp_names, chs) for m, chs in montages.items()}
        eeg64 = CausalEEGPreprocessor().preprocess_continuous_to_64hz(raw.eeg_scalp, raw.veog, raw.heog, use_car=True, use_eog=True, zero_phase=True)
        del raw.eeg_scalp, raw.veog, raw.heog
        gc.collect()
        sout = {m: [] for m in montages}
        for tr in raw.trials:
            pa, pb, _ = resolve_trial_audio_pair(mapping, audio_idx, raw.subject_id, tr.trial_index)
            if pa is None or pb is None:
                continue
            fa, fb = pa.name.lower(), pb.name.lower()
            if fa not in audio_lens or fb not in audio_lens:
                continue
            s0, s1 = tr.start_sample // 8, tr.end_sample // 8
            if (s1 - s0) < 10 * 64:
                continue
            for m, idx in res_idx.items():
                bp = extract_bandpass_zerophase(eeg64[s0:s1, idx], 1.0, 6.0, TARGET_FS_HZ)
                ez = zscore_per_trial(bp, axis=0).T.astype(np.float32)  # (C, T)
                ml = min(ez.shape[1], audio_lens[fa], audio_lens[fb])
                sout[m].append({"trial_index": tr.trial_index, "eeg": ez[:, :ml], "fa": fa, "fb": fb, "min_len": ml})
        del eeg64
        gc.collect()
        return raw.subject_id, sout

    n_cpu = min(4, os.cpu_count() or 2)
    print(f"[EEG] Preprocessing {len(eeg_files)} subjects in parallel ({n_cpu} threads) for 3 montages...")
    for sid, sout in Parallel(n_jobs=n_cpu, prefer="threads")(delayed(_prep)(mp) for mp in eeg_files):
        for m, lst in sout.items():
            data_by_m[m][sid] = lst

    dfs = {}
    metric_cols = [
        "acc_2s", "acc_5s", "acc_10s", "acc_10s_pearson", "acc_10s_accum1s",
        "acc_20s", "acc_20s_accum1s", "shuf_eeg_10s", "shuf_aud_10s",
        "mismatched_trial_10s", "permuted_ch_10s", "zero_eeg_10s", "swap_ab_10s",
    ]
    summary = {
        "config": {
            "eeg_model": args.eeg_model,
            "loss": args.loss,
            "split_mode": args.split_mode,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "subjects": args.subjects,
            "montage_channels": montages,
        },
        "montages": {},
        "paired_comparisons": {},
    }

    run_subj_set = {s.upper() for s in args.subjects} if args.subjects else None
    for m in montages:
        print(f"\n=== EXP-002 WavLM LOSO ({args.eeg_model.upper()}, {args.loss}, split={args.split_mode}): {m} ===")
        df = run_montage_loso(
            m, data_by_m[m], audio_bank, wav_to_id,
            args.eeg_model, args.loss, args.split_mode,
            args.epochs, args.batch_size, device, run_subjects=run_subj_set,
            pred_dir=out_dir / "raw_predictions",
        )
        df.to_csv(out_dir / f"wavlm_{m}_results.csv", index=False)
        dfs[m] = df
        summary["montages"][m] = {col: subject_summary_stats(df[col].tolist()) for col in metric_cols}

    if "target_6ch" in dfs and "hist_exp002_8ch" in dfs:
        for col in ["acc_2s", "acc_5s", "acc_10s", "acc_10s_accum1s", "acc_20s", "acc_20s_accum1s"]:
            summary["paired_comparisons"][f"6ch_vs_hist8ch_{col}"] = paired_montage_comparison(
                dfs["target_6ch"][col].tolist(), dfs["hist_exp002_8ch"][col].tolist()
            )
    if "target_6ch" in dfs and "near_ear_expanded_8ch" in dfs:
        for col in ["acc_2s", "acc_5s", "acc_10s", "acc_10s_accum1s", "acc_20s", "acc_20s_accum1s"]:
            summary["paired_comparisons"][f"6ch_vs_expanded8ch_{col}"] = paired_montage_comparison(
                dfs["target_6ch"][col].tolist(), dfs["near_ear_expanded_8ch"][col].tolist()
            )

    (out_dir / "exp002_wavlm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== EXP-002 WAVLM FINAL SUMMARY ({tag}, total {time.time() - t_start:.1f}s) ===")
    for m, st in summary["montages"].items():
        a10 = st["acc_10s"]
        a10_acc = st["acc_10s_accum1s"]
        a20 = st["acc_20s"]
        sh = st["shuf_eeg_10s"]
        mm = st["mismatched_trial_10s"]
        ze = st["zero_eeg_10s"]
        print(
            f"  {m:24s}: 10s={a10['mean_acc']*100:.2f}% (p={a10['p_vs_chance']:.4g}) | "
            f"10s_accum={a10_acc['mean_acc']*100:.2f}% | 20s={a20['mean_acc']*100:.2f}% | "
            f"ShufEEG={sh['mean_acc']*100:.2f}% | Mismatch={mm['mean_acc']*100:.2f}% | ZeroEEG={ze['mean_acc']*100:.2f}%"
        )
    if "6ch_vs_hist8ch_acc_10s" in summary["paired_comparisons"]:
        p_hist = summary["paired_comparisons"]["6ch_vs_hist8ch_acc_10s"]
        print(f"  Paired 6ch vs Hist-EXP002-8ch (10s): Delta = {p_hist['mean_delta_6_minus_8']*100:+.2f} pp (paired p = {p_hist['paired_p']:.4g}, Wilcoxon p = {p_hist['wilcoxon_p']:.4g})")
    if "6ch_vs_expanded8ch_acc_10s" in summary["paired_comparisons"]:
        p_exp = summary["paired_comparisons"]["6ch_vs_expanded8ch_acc_10s"]
        print(f"  Paired 6ch vs Expanded-8ch    (10s): Delta = {p_exp['mean_delta_6_minus_8']*100:+.2f} pp (paired p = {p_exp['paired_p']:.4g}, Wilcoxon p = {p_exp['wilcoxon_p']:.4g})")
    print(f"  Saved full JSON & CSVs to: {out_dir}")


if __name__ == "__main__":
    main()
