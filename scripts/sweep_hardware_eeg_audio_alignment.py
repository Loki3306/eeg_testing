"""
Stage A (Acoustic Envelope Alignment) + Stage B (EEG-to-Audio Offset Sweep)
for 6-Channel Hardware Recordings (Exploratory, No Training / No Fine-Tuning).

PROVISIONAL CHANNEL MAPPING (UNVERIFIED):
  CH1=FT8, CH2=T8, CH3=TP8, CH4=FT7, CH5=T7, CH6=TP7
  -> Reordered to [FT7, T7, TP7, FT8, T8, TP8] = indices [3, 4, 5, 0, 1, 2].
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_hardware_inference import load_hardware_tsv, preprocess_250hz_to_dualband_64hz
from src.audio.gammatone import _erb_space, extract_17ch_speech_features
from src.models.neuro_conformer_6ch import SixChannelNeuroConformerDecoder, load_compatible_weights_from_8ch
from src.selective_aad.temporal_gate import SignalQualityMonitor, StickyHysteresisGate

PROVISIONAL_CH_NAMES = ["CH1", "CH2", "CH3", "CH4", "CH5", "CH6"]
PROVISIONAL_TO_TARGET_IDX = [3, 4, 5, 0, 1, 2]  # [FT7=CH4, T7=CH5, TP7=CH6, FT8=CH1, T8=CH2, TP8=CH3]
PROVISIONAL_LABEL = "PROVISIONAL_UNVERIFIED (CH1=FT8,CH2=T8,CH3=TP8,CH4=FT7,CH5=T7,CH6=TP7)"


def audit_channel_quality(raw_250: np.ndarray, fs: float = 250.0) -> Dict:
    """Explicit CH1-CH6 signal quality check (highlighting CH3 50Hz/artifact contamination)."""
    res = {}
    for ci, cname in enumerate(PROVISIONAL_CH_NAMES):
        sig = raw_250[:, ci].astype(np.float64)
        ac = sig - np.mean(sig)
        f, pxx = signal.welch(ac, fs=fs, nperseg=min(1024, len(ac)))
        p_50 = float(np.sum(pxx[(f >= 48.0) & (f <= 52.0)]))
        p_tot = float(np.sum(pxx) + 1e-12)
        res[cname] = {
            "ac_rms": float(np.std(ac)),
            "p2p": float(np.max(ac) - np.min(ac)),
            "mains_50hz_ratio": p_50 / p_tot,
        }
    return res


def compute_envelope_64hz(wav_16k: np.ndarray, orig_fs: int = 16000, target_fs: int = 64) -> np.ndarray:
    """Computes normalized 64 Hz speech amplitude envelope for Stage A acoustic alignment."""
    env = np.abs(wav_16k.astype(np.float64))
    sos = signal.butter(4, 15.0, btype="low", fs=orig_fs, output="sos")
    env_lp = signal.sosfiltfilt(sos, env)
    env_64 = signal.resample_poly(env_lp, target_fs, orig_fs)
    return ((env_64 - np.mean(env_64)) / (np.std(env_64) + 1e-12)).astype(np.float32)


def acoustic_cross_correlation(mic_env: np.ndarray, src_env: np.ndarray, fs: int = 64) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Computes normalized cross-correlation between mic_env and src_env.
    Positive lag tau means src appears at mic_env[tau:].
    """
    n_m, n_s = len(mic_env), len(src_env)
    corr = signal.correlate(mic_env, src_env, mode="full", method="fft") / max(min(n_m, n_s), 1)
    lags = signal.correlation_lags(n_m, n_s, mode="full") / float(fs)
    best_i = int(np.argmax(corr))
    best_lag = float(lags[best_i])
    peak_r = float(corr[best_i])
    z_snr = float((peak_r - np.mean(corr)) / (np.std(corr) + 1e-12))
    return lags, corr, best_lag, peak_r, z_snr


@torch.no_grad()
def evaluate_offset_windows(
    model: SixChannelNeuroConformerDecoder,
    eeg_12: np.ndarray,
    left_17: np.ndarray,
    right_17: np.ndarray,
    attended_side: str,
    offset_sec: float,
    win_sec: float,
    device: torch.device,
    step_sec: float = 0.5,
    fs: int = 64,
) -> Dict:
    """
    Applies EEG-to-audio offset `offset_sec`:
      - If offset_sec >= 0: audio[t] aligns with eeg[t + offset_smp]
      - If offset_sec <  0: eeg[t] aligns with audio[t + |offset_smp|]
    """
    shift = int(round(offset_sec * fs))
    if shift >= 0:
        e_sub = eeg_12[shift:]
        l_sub = left_17
        r_sub = right_17
    else:
        e_sub = eeg_12
        l_sub = left_17[:, -shift:]
        r_sub = right_17[:, -shift:]

    T = min(len(e_sub), l_sub.shape[-1], r_sub.shape[-1])
    win_smp = int(win_sec * fs)
    step_smp = int(step_sec * fs)
    if T < win_smp:
        return {"acc": float("nan"), "confidence": float("nan"), "false_sw_per_min": float("nan"), "n_wins": 0, "mean_prob_att": float("nan")}

    gate = StickyHysteresisGate(alpha=0.85, threshold_switch=0.20, threshold_maintain=0.08, n_confirm=2)
    sq_mon = SignalQualityMonitor()

    we_list, wl_list, wr_list, is_art_list = [], [], [], []
    s = 0
    while s + win_smp <= T:
        e = s + win_smp
        we = e_sub[s:e]
        sq = sq_mon.check_eeg_window(we)
        we_n = ((we - we.mean(axis=0, keepdims=True)) / (we.std(axis=0, keepdims=True) + 1e-8)).T
        wl = l_sub[:, s:e]
        wr = r_sub[:, s:e]
        wl_n = (wl - wl.mean(axis=-1, keepdims=True)) / (wl.std(axis=-1, keepdims=True) + 1e-8)
        wr_n = (wr - wr.mean(axis=-1, keepdims=True)) / (wr.std(axis=-1, keepdims=True) + 1e-8)
        we_list.append(we_n)
        wl_list.append(wl_n)
        wr_list.append(wr_n)
        is_art_list.append(not sq["is_valid"])
        s += step_smp

    te = torch.from_numpy(np.stack(we_list)).float().to(device, non_blocking=True)
    tl = torch.from_numpy(np.stack(wl_list)).float().to(device, non_blocking=True)
    tr = torch.from_numpy(np.stack(wr_list)).float().to(device, non_blocking=True)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        deltas, _, _ = model(te, tl, tr)
    margins = deltas.float().cpu().numpy().tolist()

    probs_att, preds_correct, confs, decs = [], [], [], []
    for margin, is_art in zip(margins, is_art_list):
        prob_left = float(1.0 / (1.0 + np.exp(-np.clip(margin, -30.0, 30.0))))
        prob_att = prob_left if attended_side == "left" else (1.0 - prob_left)
        is_corr = (margin >= 0.0) if attended_side == "left" else (margin < 0.0)
        g_out = gate.update(float(margin), is_artifact=is_art)
        probs_att.append(prob_att)
        preds_correct.append(float(is_corr))
        confs.append(g_out["confidence"])
        decs.append(g_out["decision"])

    switches = sum(1 for i in range(1, len(decs)) if decs[i] != decs[i - 1] and decs[i] in ("A", "B"))
    dur_min = max((len(decs) * step_sec) / 60.0, 1e-6)
    return {
        "acc": float(np.mean(preds_correct)) * 100.0,
        "confidence": float(np.mean(confs)),
        "false_sw_per_min": float(switches / dur_min),
        "n_wins": len(preds_correct),
        "mean_prob_att": float(np.mean(probs_att)),
    }


def generate_plots(ac_rows: List[Dict], ac_curves: Dict, sweep_df: pd.DataFrame, plot_dir: Path):
    plot_dir.mkdir(parents=True, exist_ok=True)

    # 1. Audio envelope cross-correlation
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
    for ax, (tid, (lags_l, cl, lags_r, cr)) in zip(axes.ravel(), sorted(ac_curves.items())):
        ml = (lags_l >= -20) & (lags_l <= 20)
        mr = (lags_r >= -20) & (lags_r <= 20)
        ax.plot(lags_l[ml], cl[ml], label="left_man", alpha=0.85)
        ax.plot(lags_r[mr], cr[mr], label="right_woman", alpha=0.85)
        ax.set_title(tid)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("Stage A: Acoustic Envelope Cross-Correlation (Clean Speakers vs Mic)")
    fig.tight_layout()
    fig.savefig(plot_dir / "01_audio_envelope_alignment.png", dpi=150)
    plt.close(fig)

    # 2. Offset vs Model Accuracy (5s, 10s, 20s)
    fig, ax = plt.subplots(figsize=(9, 5))
    for w in sorted(sweep_df["win_sec"].unique()):
        sub = sweep_df[sweep_df["win_sec"] == w].groupby("offset_sec")["acc"].mean()
        ax.plot(sub.index, sub.values, marker="o", ms=3, label=f"{int(w)}s window")
    ax.axhline(50.0, color="gray", linestyle="--", label="Chance (50%)")
    ax.set_xlabel("EEG-to-Audio Offset (s)")
    ax.set_ylabel("Mean Accuracy (%)")
    ax.set_title("Stage B: Offset vs 6-Ch Model Accuracy (PROVISIONAL MAPPING)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "02_offset_vs_accuracy.png", dpi=150)
    plt.close(fig)

    # 3. Offset vs Prediction Confidence
    fig, ax = plt.subplots(figsize=(9, 5))
    for w in sorted(sweep_df["win_sec"].unique()):
        sub = sweep_df[sweep_df["win_sec"] == w].groupby("offset_sec")["confidence"].mean()
        ax.plot(sub.index, sub.values, marker="o", ms=3, label=f"{int(w)}s window")
    ax.set_xlabel("EEG-to-Audio Offset (s)")
    ax.set_ylabel("Mean Gate Confidence")
    ax.set_title("Stage B: Offset vs Prediction Confidence")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "03_offset_vs_confidence.png", dpi=150)
    plt.close(fig)

    # 4. Per-trial heatmap (10s)
    sub10 = sweep_df[sweep_df["win_sec"] == 10.0].pivot(index="trial_id", columns="offset_sec", values="acc")
    fig, ax = plt.subplots(figsize=(12, 4))
    im = ax.imshow(sub10.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
    ax.set_yticks(range(len(sub10.index)))
    ax.set_yticklabels(sub10.index)
    ax.set_xticks(range(0, len(sub10.columns), 4))
    ax.set_xticklabels([f"{c:.1f}" for c in sub10.columns[::4]])
    ax.set_xlabel("Offset (s)")
    ax.set_title("Per-Trial 10s Accuracy Across Candidate Offsets")
    fig.colorbar(im, ax=ax, label="Accuracy (%)")
    fig.tight_layout()
    fig.savefig(plot_dir / "04_per_trial_alignment_heatmap.png", dpi=150)
    plt.close(fig)

    # 5. Best offset per trial: acoustic vs model-scoring
    best_m = sweep_df[sweep_df["win_sec"] == 10.0].sort_values("acc", ascending=False).groupby("trial_id").first().reset_index()
    ac_df = pd.DataFrame(ac_rows).merge(best_m[["trial_id", "offset_sec"]], on="trial_id")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(ac_df))
    ax.bar(x - 0.18, ac_df["best_lag_attended_sec"], width=0.35, label="Acoustic Peak (Attended)")
    ax.bar(x + 0.18, ac_df["offset_sec"], width=0.35, label="Model 10s Peak (Exploratory)")
    ax.set_xticks(x)
    ax.set_xticklabels(ac_df["trial_id"])
    ax.set_ylabel("Offset (s)")
    ax.set_title("Acoustic Alignment vs Model-Selected Peak Offset per Trial")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "05_best_offset_per_trial.png", dpi=150)
    plt.close(fig)


def load_audio_16k_mono(path: Path) -> np.ndarray:
    """Loads .mp3 / .m4a / .wav as 16 kHz mono float32 via ffmpeg or librosa."""
    import subprocess
    try:
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "quiet", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"]
        )
        return np.frombuffer(raw, dtype=np.float32).copy()
    except Exception:
        import librosa
        y, _ = librosa.load(str(path), sr=16000, mono=True)
        return y.astype(np.float32)


def extract_17ch_from_16k(wav_16k: np.ndarray, fs: int = 16000, target_fs: int = 64) -> np.ndarray:
    """Extracts 17-ch [1 broadband, 8 Gammatone subbands, 8 onsets] at 64 Hz from 16 kHz mono array."""
    audio = wav_16k.astype(np.float64)
    cfs = _erb_space(100.0, 7500.0, 8)
    b_lp, a_lp = signal.butter(3, 8.0 / (fs / 2.0), btype="low")
    bands = []
    for cf in cfs:
        b_gt, a_gt = signal.gammatone(cf, "fir", fs=fs)
        comp = np.abs(signal.lfilter(b_gt, a_gt, audio)) ** 0.6
        env = signal.filtfilt(b_lp, a_lp, comp)
        bands.append(signal.resample_poly(env, 4, 1000))  # 16000 * 4 / 1000 = 64 Hz
    return extract_17ch_speech_features(np.vstack(bands).astype(np.float32), audio_lowpass_hz=8.0, fs=float(target_fs))


def main():
    parser = argparse.ArgumentParser(description="Hardware 6-Ch Acoustic Alignment + EEG-Audio Offset Sweep")
    parser.add_argument("--data-root", type=Path, required=True, help="Path to yug-6ch-dataset / aad_data_6_channels / aad_6ch_dtu_compatible")
    parser.add_argument("--checkpoint-8ch", type=Path, default=REPO_ROOT / "checkpoints" / "hybrid_neuro_conformer_seed44.pt")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "hardware_alignment_sweep")
    parser.add_argument("--offset-min", type=float, default=-15.0)
    parser.add_argument("--offset-max", type=float, default=20.0)
    parser.add_argument("--offset-step", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Auto-detect raw aad_data_6_channels vs pre-converted aad_6ch_dtu_compatible
    root = args.data_root
    if (root / "aad_data_6_channels").exists():
        root = root / "aad_data_6_channels"
    is_processed = (root / "metadata" / "trial_metadata.csv").exists()

    if is_processed:
        meta_df = pd.read_csv(root / "metadata" / "trial_metadata.csv")
        left_16k = np.load(root / "audio" / "source_audio" / "left_man_16k_mono.npy")
        right_16k = np.load(root / "audio" / "source_audio" / "right_woman_16k_mono.npy")
        left_17 = np.load(root / "audio" / "gammatone" / "left_man_17ch_64hz.npy").astype(np.float32)
        right_17 = np.load(root / "audio" / "gammatone" / "right_woman_17ch_64hz.npy").astype(np.float32)
        trial_specs = [
            {
                "trial_id": r["trial_id"],
                "side": str(r["attention_side"]).strip().lower(),
                "mic_fn": lambda tid=r["trial_id"]: np.load(root / "audio" / "microphone_audio" / f"{tid}_mic_16k_mono.npy"),
                "eeg_fn": lambda tid=r["trial_id"]: np.load(root / "eeg" / "raw_converted" / f"{tid}_eeg_250hz_uV.npy").T,
            }
            for _, r in meta_df.iterrows()
        ]
    else:
        left_16k = load_audio_16k_mono(root / "left_man.mp3")
        right_16k = load_audio_16k_mono(root / "right_woman.mp3")
        left_17 = extract_17ch_from_16k(left_16k)
        right_17 = extract_17ch_from_16k(right_16k)
        raw_trials = [
            ("trial_01", "1_left", "left", "Device_1_Volts.xls"),
            ("trial_02", "2_rught", "right", "Device_2_Volts.xls"),
            ("trial_03", "3_left", "left", "Device_3_Volts.xls"),
            ("trial_04", "4_right", "right", "Device_4_Volts.xls"),
            ("trial_05", "5_left", "left", "Device_5_Volts.xls"),
            ("trial_06", "6_right", "right", "Device_6_Volts.xls"),
        ]
        trial_specs = [
            {
                "trial_id": tid,
                "side": side,
                "mic_fn": lambda fld=fld: load_audio_16k_mono(root / fld / "Recording.m4a"),
                "eeg_fn": lambda fld=fld, xf=xf: load_hardware_tsv(root / fld / xf, PROVISIONAL_CH_NAMES),
            }
            for tid, fld, side, xf in raw_trials
        ]

    left_env = compute_envelope_64hz(left_16k)
    right_env = compute_envelope_64hz(right_16k)

    model = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17).to(device)
    loaded, skipped = load_compatible_weights_from_8ch(model, args.checkpoint_8ch)
    print(f"[MODEL] Loaded {loaded} tensors from {args.checkpoint_8ch.name} (skipped {skipped}); mapping={PROVISIONAL_LABEL}")

    offsets = np.round(np.arange(args.offset_min, args.offset_max + 1e-6, args.offset_step), 3)
    ac_rows, ac_curves, sweep_rows, quality_audit = [], {}, [], {}

    for spec in trial_specs:
        tid, side = spec["trial_id"], spec["side"]
        mic_16k = spec["mic_fn"]()
        mic_env = compute_envelope_64hz(mic_16k)
        lags_l, cl, bl_l, rl, zl = acoustic_cross_correlation(mic_env, left_env)
        lags_r, cr, bl_r, rr, zr = acoustic_cross_correlation(mic_env, right_env)
        ac_curves[tid] = (lags_l, cl, lags_r, cr)
        ac_rows.append({
            "trial_id": tid, "attention_side": side,
            "best_lag_left_sec": bl_l, "r_left": rl, "z_left": zl,
            "best_lag_right_sec": bl_r, "r_right": rr, "z_right": zr,
            "best_lag_attended_sec": bl_l if side == "left" else bl_r,
        })

        raw_250 = spec["eeg_fn"]()  # (30000, 6) in CH1..CH6 order
        quality_audit[tid] = audit_channel_quality(raw_250, fs=250.0)
        reordered_250 = raw_250[:, PROVISIONAL_TO_TARGET_IDX]
        eeg_12 = preprocess_250hz_to_dualband_64hz(reordered_250)

        for w_sec in (5.0, 10.0, 20.0):
            for off in offsets:
                m = evaluate_offset_windows(model, eeg_12, left_17, right_17, side, float(off), w_sec, device)
                sweep_rows.append({"trial_id": tid, "attention_side": side, "win_sec": w_sec, "offset_sec": float(off), **m})
        print(f"  [SWEEP DONE] {tid} ({side}): acoustic_att={bl_l if side == 'left' else bl_r:+.2f}s", flush=True)

    sweep_df = pd.DataFrame(sweep_rows)
    pd.DataFrame(ac_rows).to_csv(args.output_dir / "stageA_acoustic_alignment.csv", index=False)
    sweep_df.to_csv(args.output_dir / "stageB_offset_sweep.csv", index=False)
    (args.output_dir / "channel_quality_audit.json").write_text(json.dumps(quality_audit, indent=2), encoding="utf-8")

    # Non-circular summary
    best_ac = float(np.median([r["best_lag_attended_sec"] for r in ac_rows]))
    mean10 = sweep_df[sweep_df["win_sec"] == 10.0].groupby("offset_sec")["acc"].mean()
    best_model_off = float(mean10.idxmax())
    summary = {
        "mapping_status": PROVISIONAL_LABEL,
        "exploratory_only": True,
        "n_trials": len(ac_rows),
        "n_participants": 1,
        "stageA_median_acoustic_offset_sec": best_ac,
        "stageB_best_10s_model_offset_sec": best_model_off,
        "stageB_best_10s_mean_acc": float(mean10.max()),
        "acoustic_minus_model_offset_sec": round(best_ac - best_model_off, 3),
    }
    (args.output_dir / "alignment_sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    generate_plots(ac_rows, ac_curves, sweep_df, args.output_dir / "plots")
    print("[DONE] Sweep summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
