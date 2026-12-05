"""
Strictly Window-Causal Six-Channel Ridge Diagnostic Engine: LOSO, LOTO, and Story-Block LOBO.

Guarantees:
  1. External trial EEG input is strictly `(T, 6)` physical uV (`FT7, T7, TP7, FT8, T8, TP8`).
  2. Internal deterministic 9-channel spatial map (`raw_plus_bilateral_9ch`) + causal 1-8 Hz
     Butterworth `sosfilt` reset per trial (zero `filtfilt`, zero cross-trial state).
  3. Window-bounded backward lag alignment: on any window `[s, s + W)`, reconstructs audio frames
     `[s, s + W - L)` from EEG frames `[s, s + W)` (`max_eeg_index = s + W - 1`), fixing the
     `+250 ms` window-boundary lookahead present in legacy `ridge_baseline.py`.
  4. Fold-internal feature standardization (`mu_F, sigma_F` fitted strictly on each fold's training
     trials — zero validation or test data ever enters standardization or hyperparameter selection).
  5. Exact closed-form sufficient-statistics solver verified against brute-force standardized Ridge.
  6. Executes all 5 negative controls (`zero_eeg`, `shuffled_eeg_time`, `swap_ab`,
     `mismatched_trial`, `time_shift_10s`) under identical splits and trained weights.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy import signal, stats

from scripts.experiments.negative_controls import _derangement
from src.preprocessing.experimental.hardware_compatible_causal_preproc import PhysicalUVQualityMonitor
from src.selective_aad.metrics import calculate_selective_metrics, compute_temporal_stability_metrics
from src.selective_aad.temporal_gate import StickyHysteresisGate

DEFAULT_ALPHAS: Tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)


# ─── Story-Block Discovery & Validation ───────────────────────────────────────

def identify_and_validate_story_blocks(mapping: Dict) -> Dict[str, Dict]:
    """
    Extracts and validates contiguous attended-story blocks for every DTU subject in `audio_mapping.json`.
    Raises RuntimeError if any attended story reappears non-contiguously or if attended/unattended wavs overlap.
    """
    report: Dict[str, Dict] = {}
    subjects = sorted(mapping.keys(), key=lambda s: int(s[1:]))
    for sid in subjects:
        s_map = mapping[sid]
        t_keys = sorted(s_map.keys(), key=lambda k: int(k.split("_")[1]))
        trial_meta: List[Dict] = []
        wavs_a, wavs_b = [], []
        for tk in t_keys:
            t_idx = int(tk.split("_")[1])
            fa = s_map[tk]["wavA"]["filename"].strip().lower()
            fb = s_map[tk]["wavB"]["filename"].strip().lower()
            wavs_a.append(fa)
            wavs_b.append(fb)
            att_story = "_".join(fa.split("_")[:2])
            unatt_story = "_".join(fb.split("_")[:2])
            att_spk = "male" if fa.startswith("aske") else ("female" if fa.startswith("marianne") else "unknown")
            trial_meta.append(
                {
                    "trial_index": t_idx,
                    "wavA": fa,
                    "wavB": fb,
                    "attended_story": att_story,
                    "unattended_story": unatt_story,
                    "attended_speaker": att_spk,
                }
            )

        overlap_ab = set(wavs_a) & set(wavs_b)
        if overlap_ab:
            raise RuntimeError(f"Subject {sid} has overlapping wavA and wavB files: {overlap_ab}")

        blocks: List[Dict] = []
        seen_stories = set()
        b_id = 0
        start_pos = 0
        for pos in range(1, len(trial_meta) + 1):
            is_end = (pos == len(trial_meta)) or (trial_meta[pos]["attended_story"] != trial_meta[start_pos]["attended_story"])
            if is_end:
                st_name = trial_meta[start_pos]["attended_story"]
                if st_name in seen_stories:
                    raise RuntimeError(
                        f"Non-contiguous story block in {sid}: '{st_name}' reappeared at trial {trial_meta[start_pos]['trial_index']}"
                    )
                seen_stories.add(st_name)
                t_indices = [trial_meta[k]["trial_index"] for k in range(start_pos, pos)]
                for k in range(start_pos, pos):
                    trial_meta[k]["block_id"] = b_id
                blocks.append(
                    {
                        "block_id": b_id,
                        "attended_story": st_name,
                        "attended_speaker": trial_meta[start_pos]["attended_speaker"],
                        "start_trial": t_indices[0],
                        "end_trial": t_indices[-1],
                        "n_trials": len(t_indices),
                        "trial_indices": t_indices,
                    }
                )
                b_id += 1
                start_pos = pos

        trial_to_block = {m["trial_index"]: m["block_id"] for m in trial_meta}
        report[sid] = {
            "subject_id": sid,
            "n_trials": len(trial_meta),
            "n_blocks": len(blocks),
            "male_trials": sum(1 for m in trial_meta if m["attended_speaker"] == "male"),
            "female_trials": sum(1 for m in trial_meta if m["attended_speaker"] == "female"),
            "blocks": blocks,
            "trial_to_block": trial_to_block,
            "trials": trial_meta,
        }
    return report


# ─── Causal 6->9ch Spatial & Window-Bounded Lag Features ──────────────────────

def derive_causal_9ch_speechband(eeg_6ch_uv: np.ndarray, fs_hz: float = 64.0) -> np.ndarray:
    """
    Enforces `(T, 6)` input (`[FT7, T7, TP7, FT8, T8, TP8]`), applies causal 1.0-8.0 Hz
    2nd-order Butterworth `sosfilt` (fresh state per trial), and deterministically appends
    the 3 bilateral differences (`FT7-FT8`, `T7-T8`, `TP7-TP8`) -> `(T, 9)` float64.
    """
    if eeg_6ch_uv.ndim != 2 or eeg_6ch_uv.shape[1] != 6:
        raise ValueError(f"Six-channel contract violation: expected (T, 6), got {eeg_6ch_uv.shape}")
    if not np.isfinite(eeg_6ch_uv).all():
        raise ValueError("Non-finite values in 6-channel EEG input.")
    if len(eeg_6ch_uv) == 0:
        return np.empty((0, 9), dtype=np.float64)

    x6 = eeg_6ch_uv.astype(np.float64)
    sos_bp = signal.butter(2, [1.0 / (fs_hz / 2.0), 8.0 / (fs_hz / 2.0)], btype="bandpass", output="sos")
    zi = signal.sosfilt_zi(sos_bp)[:, :, None] * x6[0:1, :]
    x6_bp, _ = signal.sosfilt(sos_bp, x6, axis=0, zi=zi)

    bilateral = x6_bp[:, :3] - x6_bp[:, 3:6]  # FT7-FT8, T7-T8, TP7-TP8
    return np.concatenate([x6_bp, bilateral], axis=1)


def build_window_bounded_lag_matrix(eeg_9ch: np.ndarray, max_lag_samples: int = 16) -> np.ndarray:
    """
    Constructs lag-complete design matrix strictly inside `eeg_9ch` of length `W`.
    Returns `(W - max_lag_samples, C * (max_lag_samples + 1))` where row `k` uses ONLY
    `eeg_9ch[k + 0], ..., eeg_9ch[k + max_lag_samples]` (`<= W - 1`) to reconstruct audio at `k`.
    """
    if max_lag_samples < 0:
        raise ValueError(f"max_lag_samples must be >= 0, got {max_lag_samples}")
    w_len, n_ch = eeg_9ch.shape
    m_valid = w_len - max_lag_samples
    if m_valid <= 0:
        return np.empty((0, n_ch * (max_lag_samples + 1)), dtype=np.float64)

    cols = [eeg_9ch[tau : tau + m_valid] for tau in range(max_lag_samples + 1)]
    return np.concatenate(cols, axis=1).astype(np.float64)


# ─── Sufficient Statistics & Fold-Internal Standardized Solver ────────────────

@dataclass
class PreparedRidgeTrial:
    subject_id: str
    trial_index: int
    block_id: int
    attended_story: str
    attended_speaker: str
    min_len: int
    eeg_6ch_uv: np.ndarray   # (T, 6) physical uV post-DC-block (for quality monitor & shuffled control)
    X_lag: np.ndarray        # (T - L, 153) float64 unstandardized window-bounded lag rows
    ya: np.ndarray           # (T,) float64 attended broadband envelope
    yb: np.ndarray           # (T,) float64 unattended broadband envelope
    n_rows: int
    sum_x: np.ndarray        # (P,)
    sum_x2: np.ndarray       # (P,)
    gram: np.ndarray         # (P, P) = X_lag^T X_lag
    xty: np.ndarray          # (P,)   = X_lag^T ya[:T-L]
    sum_y: float


def prepare_ridge_trial(
    subject_id: str,
    trial_index: int,
    block_id: int,
    attended_story: str,
    attended_speaker: str,
    eeg_6ch_uv: np.ndarray,
    env_a: np.ndarray,
    env_b: np.ndarray,
    fs_hz: float = 64.0,
    max_lag_samples: int = 16,
) -> PreparedRidgeTrial:
    if eeg_6ch_uv.ndim != 2 or eeg_6ch_uv.shape[1] != 6:
        raise ValueError(f"Six-channel contract violation in prepare_ridge_trial: {eeg_6ch_uv.shape}")
    ml = min(len(eeg_6ch_uv), len(env_a), len(env_b))
    if ml <= max_lag_samples + 8:
        raise ValueError(f"Trial too short ({ml} samples) for max_lag_samples={max_lag_samples}")

    eeg_trim = np.asarray(eeg_6ch_uv[:ml], dtype=np.float32)
    ya = np.asarray(env_a[:ml], dtype=np.float64)
    yb = np.asarray(env_b[:ml], dtype=np.float64)

    eeg_9 = derive_causal_9ch_speechband(eeg_trim, fs_hz=fs_hz)
    X_lag = build_window_bounded_lag_matrix(eeg_9, max_lag_samples=max_lag_samples)
    y_target = ya[: len(X_lag)]

    return PreparedRidgeTrial(
        subject_id=subject_id,
        trial_index=int(trial_index),
        block_id=int(block_id),
        attended_story=attended_story,
        attended_speaker=attended_speaker,
        min_len=int(ml),
        eeg_6ch_uv=eeg_trim,
        X_lag=X_lag,
        ya=ya,
        yb=yb,
        n_rows=int(len(X_lag)),
        sum_x=np.sum(X_lag, axis=0),
        sum_x2=np.sum(X_lag * X_lag, axis=0),
        gram=X_lag.T @ X_lag,
        xty=X_lag.T @ y_target,
        sum_y=float(np.sum(y_target)),
    )


def solve_standardized_ridge_from_stats(
    train_trials: Sequence[PreparedRidgeTrial],
    alpha: float,
    eps_std: float = 1e-8,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """
    Fits z-score parameters `(mu_F, sigma_F)` and centered target mean `y_bar` STRICTLY on
    `train_trials`, solves `(X_std^T X_std + alpha I) w_std = X_std^T (y - y_bar)`, and maps
    back to raw coordinates `w_raw = w_std / sigma_F`, `b_raw = y_bar - mu_F . w_raw`.
    """
    if len(train_trials) == 0:
        raise ValueError("train_trials cannot be empty.")
    if alpha <= 0.0:
        raise ValueError(f"Ridge alpha must be > 0, got {alpha}")

    n_total = sum(t.n_rows for t in train_trials)
    p_dim = train_trials[0].sum_x.shape[0]
    sum_x = np.zeros(p_dim, dtype=np.float64)
    sum_x2 = np.zeros(p_dim, dtype=np.float64)
    gram = np.zeros((p_dim, p_dim), dtype=np.float64)
    xty = np.zeros(p_dim, dtype=np.float64)
    sum_y = 0.0

    for t in train_trials:
        sum_x += t.sum_x
        sum_x2 += t.sum_x2
        gram += t.gram
        xty += t.xty
        sum_y += t.sum_y

    mu = sum_x / float(n_total)
    var = np.maximum(sum_x2 / float(n_total) - mu * mu, 0.0)
    sigma = np.sqrt(var + eps_std)
    y_bar = sum_y / float(n_total)

    inv_s = 1.0 / sigma
    g_cent = gram - float(n_total) * np.outer(mu, mu)
    xtx_std = (g_cent * inv_s[:, None]) * inv_s[None, :]
    xtx_std = 0.5 * (xtx_std + xtx_std.T)
    xtx_std[np.diag_indices(p_dim)] += float(alpha)

    xty_std = (xty - float(n_total) * y_bar * mu) * inv_s
    w_std = np.linalg.solve(xtx_std, xty_std)
    w_raw = w_std * inv_s
    b_raw = float(y_bar - np.dot(mu, w_raw))
    return w_raw, b_raw, mu, sigma


# ─── Window-Bounded Scoring & Controls ────────────────────────────────────────

def _safe_pearson_1d(a: np.ndarray, b: np.ndarray) -> float:
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    da = a - np.mean(a)
    db = b - np.mean(b)
    denom = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
    if denom < 1e-15:
        return 0.0
    return float(np.sum(da * db) / denom)


def score_trial_windows(
    tr: PreparedRidgeTrial,
    w_raw: np.ndarray,
    win_smp: int,
    step_smp: int,
    max_lag_samples: int = 16,
    control_mode: str = "true",
    paired_audio_trial: PreparedRidgeTrial | None = None,
    fs_hz: float = 64.0,
    seed: int = 44,
) -> np.ndarray:
    """
    Computes strictly window-bounded margins `r(yhat, yA) - r(yhat, yB)` across windows `[s, s + win_smp)`.
    Inside each window, ONLY `eeg[s : s + win_smp]` and `audio[s : s + win_smp - max_lag_samples]` are used.
    """
    m_win = win_smp - max_lag_samples
    if m_win <= 2:
        raise ValueError(f"Window {win_smp} too short for max_lag_samples={max_lag_samples}")

    if control_mode == "mismatched_trial":
        if paired_audio_trial is None or paired_audio_trial.trial_index == tr.trial_index:
            raise ValueError("mismatched_trial requires a distinct paired_audio_trial.")
        eff_len = min(tr.min_len, paired_audio_trial.min_len)
        ya_src = paired_audio_trial.ya[:eff_len]
        yb_src = paired_audio_trial.yb[:eff_len]
    else:
        eff_len = tr.min_len
        ya_src = tr.ya[:eff_len]
        yb_src = tr.yb[:eff_len]

    starts = list(range(0, eff_len - win_smp + 1, step_smp))
    if not starts:
        return np.empty((0,), dtype=np.float32)

    if control_mode == "zero_eeg":
        return np.zeros((len(starts),), dtype=np.float32)

    if control_mode == "shuffled_eeg_time":
        rng = np.random.default_rng(seed + int(tr.trial_index) * 997)
        margins = np.empty((len(starts),), dtype=np.float32)
        for idx_w, s in enumerate(starts):
            w_eeg = tr.eeg_6ch_uv[s : s + win_smp]
            perm = rng.permutation(win_smp)
            w_shuf_9 = derive_causal_9ch_speechband(w_eeg[perm], fs_hz=fs_hz)
            X_w = build_window_bounded_lag_matrix(w_shuf_9, max_lag_samples=max_lag_samples)
            yhat_w = X_w @ w_raw
            ra = _safe_pearson_1d(yhat_w, ya_src[s : s + m_win])
            rb = _safe_pearson_1d(yhat_w, yb_src[s : s + m_win])
            margins[idx_w] = float(ra - rb)
        return margins

    # Exact fast slice equivalence: X_lag[s : s + m_win] uses ONLY eeg_9ch[s : s + win_smp]
    yhat_full = tr.X_lag @ w_raw
    span = max(1, eff_len - win_smp + 1)
    shift_smp = int(10.0 * fs_hz)
    eff_shift = shift_smp if eff_len >= 2 * shift_smp else max(1, span // 2)

    margins = np.empty((len(starts),), dtype=np.float32)
    for idx_w, s in enumerate(starts):
        yh = yhat_full[s : s + m_win]
        if control_mode == "time_shift_10s":
            s_aud = (s + eff_shift) % span
            a_seg = ya_src[s_aud : s_aud + m_win]
            b_seg = yb_src[s_aud : s_aud + m_win]
        elif control_mode == "swap_ab":
            a_seg = yb_src[s : s + m_win]
            b_seg = ya_src[s : s + m_win]
        elif control_mode in ("true", "mismatched_trial"):
            a_seg = ya_src[s : s + m_win]
            b_seg = yb_src[s : s + m_win]
        else:
            raise ValueError(f"Unsupported control_mode '{control_mode}'")

        margins[idx_w] = float(_safe_pearson_1d(yh, a_seg) - _safe_pearson_1d(yh, b_seg))
    return margins


def _margins_to_acc(margins: np.ndarray) -> float:
    if len(margins) == 0:
        return 50.0
    scores = np.where(np.abs(margins) < 1e-12, 0.5, (margins > 0.0).astype(np.float64))
    return float(np.mean(scores) * 100.0)


def _symmetric_auroc(margins: np.ndarray) -> float:
    """Computes symmetric binary AUROC over (+margins -> 1, -margins -> 0) via exact rank-sum."""
    if len(margins) == 0:
        return 50.0
    pos = margins.astype(np.float64)
    neg = -pos
    all_v = np.concatenate([pos, neg])
    ranks = stats.rankdata(all_v, method="average")
    n = len(pos)
    auc = (np.sum(ranks[:n]) - n * (n + 1) / 2.0) / float(n * n)
    return float(auc * 100.0)


def evaluate_test_trials_raw_parts(
    test_trials: Sequence[PreparedRidgeTrial],
    mm_partner_by_tid: Dict[int, PreparedRidgeTrial],
    w_raw: np.ndarray,
    fs_hz: float = 64.0,
    max_lag_samples: int = 16,
    seed: int = 44,
) -> List[Dict]:
    win_5 = int(5.0 * fs_hz)
    step_05 = int(0.5 * fs_hz)
    step_5 = int(5.0 * fs_hz)
    win_10 = int(10.0 * fs_hz)
    win_20 = int(20.0 * fs_hz)
    uv_mon = PhysicalUVQualityMonitor()

    parts: List[Dict] = []
    for tr in test_trials:
        m5 = score_trial_windows(tr, w_raw, win_5, step_05, max_lag_samples, "true", fs_hz=fs_hz, seed=seed)
        m10 = score_trial_windows(tr, w_raw, win_10, win_10, max_lag_samples, "true", fs_hz=fs_hz, seed=seed)
        m20 = score_trial_windows(tr, w_raw, win_20, win_20, max_lag_samples, "true", fs_hz=fs_hz, seed=seed)
        cz = score_trial_windows(tr, w_raw, win_5, step_5, max_lag_samples, "zero_eeg", fs_hz=fs_hz, seed=seed)
        cs = score_trial_windows(tr, w_raw, win_5, step_5, max_lag_samples, "shuffled_eeg_time", fs_hz=fs_hz, seed=seed)
        csw = score_trial_windows(tr, w_raw, win_5, step_5, max_lag_samples, "swap_ab", fs_hz=fs_hz, seed=seed)
        cmm = score_trial_windows(
            tr, w_raw, win_5, step_5, max_lag_samples, "mismatched_trial",
            paired_audio_trial=mm_partner_by_tid[tr.trial_index], fs_hz=fs_hz, seed=seed
        )
        csh = score_trial_windows(tr, w_raw, win_5, step_5, max_lag_samples, "time_shift_10s", fs_hz=fs_hz, seed=seed)

        gate = StickyHysteresisGate(
            alpha=0.85, threshold_switch=0.10, threshold_maintain=0.04, n_confirm=2, deadband_timeout_steps=24, temperature=4.0
        )
        ds, gs = [], []
        valid_cnt = 0
        for idx_w, val in enumerate(m5):
            s0 = idx_w * step_05
            q = uv_mon.check_uv_window(tr.eeg_6ch_uv[s0 : s0 + win_5])
            if q["is_valid"]:
                valid_cnt += 1
            out_g = gate.update(float(val) * 4.0, is_artifact=not bool(q["is_valid"]))
            ds.append(out_g["decision"])
            gs.append(out_g["gain_a"])
        fsw = compute_temporal_stability_metrics(np.array(ds), np.repeat("A", len(ds)), 0.5)["false_switches_per_minute"] if len(ds) > 0 else 0.0

        tr_mean_margin = float(np.mean(m5)) if len(m5) > 0 else 0.0
        parts.append(
            {
                "trial_index": tr.trial_index,
                "m5": m5,
                "m10": m10,
                "m20": m20,
                "cz": cz,
                "cs": cs,
                "csw": csw,
                "cmm": cmm,
                "csh": csh,
                "decs": np.array(ds),
                "gains": np.array(gs, dtype=np.float64),
                "fsw": float(fsw),
                "row": {
                    "subject": tr.subject_id,
                    "trial_index": tr.trial_index,
                    "block_id": tr.block_id,
                    "attended_story": tr.attended_story,
                    "attended_speaker": tr.attended_speaker,
                    "t1_5s_acc": round(_margins_to_acc(m5), 2),
                    "trial_majority_correct": float(0.5 if abs(tr_mean_margin) < 1e-12 else (1.0 if tr_mean_margin > 0 else 0.0)),
                    "mean_margin": round(tr_mean_margin, 5),
                    "uv_valid_pct": round(100.0 * valid_cnt / max(1, len(m5)), 2),
                    "ctrl_time_shift_10s": round(_margins_to_acc(csh), 2),
                },
            }
        )
    return parts


def _build_mm_partner_map(subject_trials: Sequence[PreparedRidgeTrial], seed: int = 44) -> Dict[int, PreparedRidgeTrial]:
    rng = np.random.default_rng(seed + 123)
    perm = _derangement(len(subject_trials), rng)
    return {subject_trials[i].trial_index: subject_trials[int(perm[i])] for i in range(len(subject_trials))}


def aggregate_subject_oof_parts(parts: Sequence[Dict]) -> Tuple[Dict[str, float], List[Dict], Dict[str, np.ndarray]]:
    """Identical window-concatenated OOF metric aggregator shared by LOSO, LOTO, and LOBO."""
    ordered = sorted(parts, key=lambda p: p["trial_index"])
    flat_t1 = np.concatenate([p["m5"] for p in ordered]) if ordered else np.empty((0,))
    flat_decs = np.concatenate([p["decs"] for p in ordered]) if ordered else np.empty((0,), dtype=str)
    flat_gains = np.concatenate([p["gains"] for p in ordered]) if ordered else np.empty((0,))
    gt = np.repeat("A", len(flat_decs))
    m_st = calculate_selective_metrics(flat_decs, gt) if len(flat_decs) > 0 else {"selective_accuracy": 0.5, "accepted_count": 0}
    sticky_acc = m_st["selective_accuracy"] * 100.0 if m_st["accepted_count"] > 0 else _margins_to_acc(flat_t1)
    sticky_cov = float(np.mean(flat_gains >= 0.80) * 100.0) if len(flat_gains) > 0 else 0.0
    trial_rows = [p["row"] for p in ordered]

    metrics = {
        "t1_5s_acc": round(_margins_to_acc(flat_t1), 2),
        "t1_5s_auroc": round(_symmetric_auroc(flat_t1), 2),
        "trial_acc": round(float(np.mean([r["trial_majority_correct"] for r in trial_rows]) * 100.0), 2),
        "acc_10s": round(_margins_to_acc(np.concatenate([p["m10"] for p in ordered])), 2),
        "acc_20s": round(_margins_to_acc(np.concatenate([p["m20"] for p in ordered])), 2),
        "sticky_5s": round(sticky_acc, 2),
        "sticky_cov": round(sticky_cov, 2),
        "sticky_fsw": round(float(np.mean([p["fsw"] for p in ordered])), 2),
        "ctrl_zero_eeg": round(_margins_to_acc(np.concatenate([p["cz"] for p in ordered])), 2),
        "ctrl_shuf_eeg": round(_margins_to_acc(np.concatenate([p["cs"] for p in ordered])), 2),
        "ctrl_swap_ab": round(_margins_to_acc(np.concatenate([p["csw"] for p in ordered])), 2),
        "ctrl_mismatched_trial": round(_margins_to_acc(np.concatenate([p["cmm"] for p in ordered])), 2),
        "ctrl_time_shift_10s": round(_margins_to_acc(np.concatenate([p["csh"] for p in ordered])), 2),
    }
    oof_trial_ids = np.concatenate([np.full(len(p["m5"]), p["trial_index"], dtype=np.int32) for p in ordered])
    return metrics, trial_rows, {"trial_ids": oof_trial_ids, "margins_5s": flat_t1.astype(np.float32)}


# ─── Three Diagnostic Protocols: LOSO, LOTO, LOBO ─────────────────────────────

def _select_alpha_inner_cv(
    folds: List[Tuple[List[PreparedRidgeTrial], List[PreparedRidgeTrial]]],
    alphas: Sequence[float],
    fs_hz: float = 64.0,
    max_lag_samples: int = 16,
) -> float:
    win_5 = int(5.0 * fs_hz)
    m_win = win_5 - max_lag_samples
    n_alphas = len(alphas)
    alpha_scores = np.zeros(n_alphas, dtype=np.float64)

    for tr_in, va_in in folds:
        W_mat = np.column_stack([
            solve_standardized_ridge_from_stats(tr_in, alpha=float(a))[0] for a in alphas
        ])  # (P, n_alphas)

        margins_per_alpha: List[np.ndarray] = [[] for _ in range(n_alphas)]  # type: ignore[misc]
        for v in va_in:
            starts = range(0, v.min_len - win_5 + 1, win_5)
            n_w = len(starts)
            if n_w == 0:
                continue
            Yhat = v.X_lag @ W_mat  # (T - L, n_alphas)
            # Vectorized non-overlapping 5s window Pearson correlation across all alphas
            yh_w = np.stack([Yhat[s : s + m_win] for s in starts], axis=0)  # (n_w, m_win, n_alphas)
            ya_w = np.stack([v.ya[s : s + m_win] for s in starts], axis=0)[:, :, None]  # (n_w, m_win, 1)
            yb_w = np.stack([v.yb[s : s + m_win] for s in starts], axis=0)[:, :, None]

            yh_c = yh_w - np.mean(yh_w, axis=1, keepdims=True)
            ya_c = ya_w - np.mean(ya_w, axis=1, keepdims=True)
            yb_c = yb_w - np.mean(yb_w, axis=1, keepdims=True)

            yh_ss = np.sum(yh_c * yh_c, axis=1)
            ya_ss = np.sum(ya_c * ya_c, axis=1)
            yb_ss = np.sum(yb_c * yb_c, axis=1)

            ra = np.sum(yh_c * ya_c, axis=1) / np.sqrt(np.maximum(yh_ss * ya_ss, 1e-24))
            rb = np.sum(yh_c * yb_c, axis=1) / np.sqrt(np.maximum(yh_ss * yb_ss, 1e-24))
            ra = np.where((yh_ss < 1e-20) | (ya_ss < 1e-20), 0.0, ra)
            rb = np.where((yh_ss < 1e-20) | (yb_ss < 1e-20), 0.0, rb)
            diff = ra - rb  # (n_w, n_alphas)
            for ai in range(n_alphas):
                margins_per_alpha[ai].append(diff[:, ai])

        for ai in range(n_alphas):
            if margins_per_alpha[ai]:
                alpha_scores[ai] += _margins_to_acc(np.concatenate(margins_per_alpha[ai]))
            else:
                alpha_scores[ai] += 50.0

    best_idx = int(np.argmax(alpha_scores))
    return float(alphas[best_idx])


def run_loso_ridge_protocol(
    subj_trials: Dict[str, List[PreparedRidgeTrial]],
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    fs_hz: float = 64.0,
    max_lag_samples: int = 16,
    seed: int = 44,
) -> Dict:
    subjects = sorted(subj_trials.keys(), key=lambda s: int(s[1:]))
    per_subject: Dict[str, Dict] = {}
    all_trial_rows: List[Dict] = []
    oof_by_subj: Dict[str, Dict[str, np.ndarray]] = {}

    for te_sid in subjects:
        tr_sids = [s for s in subjects if s != te_sid]
        n_inner = min(5, len(tr_sids))
        inner_folds = []
        for k in range(n_inner):
            va_sids = set(tr_sids[k::n_inner])
            tr_in = [t for s in tr_sids if s not in va_sids for t in subj_trials[s]]
            va_in = [t for s in tr_sids if s in va_sids for t in subj_trials[s]]
            inner_folds.append((tr_in, va_in))

        best_alpha = _select_alpha_inner_cv(inner_folds, alphas, fs_hz=fs_hz, max_lag_samples=max_lag_samples)
        full_train = [t for s in tr_sids for t in subj_trials[s]]
        w_raw, _, _, _ = solve_standardized_ridge_from_stats(full_train, alpha=best_alpha)

        te_list = subj_trials[te_sid]
        mm_map = _build_mm_partner_map(te_list, seed=seed)
        parts = evaluate_test_trials_raw_parts(te_list, mm_map, w_raw, fs_hz=fs_hz, max_lag_samples=max_lag_samples, seed=seed)
        m, tr_rows, oof = aggregate_subject_oof_parts(parts)
        m["selected_alpha"] = best_alpha
        m["n_train_subjects"] = len(tr_sids)
        m["n_train_trials"] = len(full_train)
        per_subject[te_sid] = m
        all_trial_rows.extend(tr_rows)
        oof_by_subj[te_sid] = oof

    return {"protocol": "LOSO", "per_subject": per_subject, "trial_rows": all_trial_rows, "oof": oof_by_subj}


def run_loto_ridge_protocol(
    subj_trials: Dict[str, List[PreparedRidgeTrial]],
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    fs_hz: float = 64.0,
    max_lag_samples: int = 16,
    seed: int = 44,
) -> Dict:
    subjects = sorted(subj_trials.keys(), key=lambda s: int(s[1:]))
    per_subject: Dict[str, Dict] = {}
    all_trial_rows: List[Dict] = []
    oof_by_subj: Dict[str, Dict[str, np.ndarray]] = {}

    for sid in subjects:
        trials = subj_trials[sid]
        if len(trials) < 3:
            raise ValueError(f"LOTO requires >= 3 trials for subject {sid}, got {len(trials)}")

        mm_map = _build_mm_partner_map(trials, seed=seed)
        subj_parts: List[Dict] = []
        selected_alphas: List[float] = []
        for idx_te, te_tr in enumerate(trials):
            rem = [t for j, t in enumerate(trials) if j != idx_te]
            n_inner = min(5, len(rem))
            inner_folds = []
            for k in range(n_inner):
                va_idx = set(range(k, len(rem), n_inner))
                tr_in = [rem[j] for j in range(len(rem)) if j not in va_idx]
                va_in = [rem[j] for j in range(len(rem)) if j in va_idx]
                inner_folds.append((tr_in, va_in))
            best_a = _select_alpha_inner_cv(inner_folds, alphas, fs_hz=fs_hz, max_lag_samples=max_lag_samples)
            selected_alphas.append(best_a)
            w_raw, _, _, _ = solve_standardized_ridge_from_stats(rem, alpha=best_a)
            subj_parts.extend(
                evaluate_test_trials_raw_parts([te_tr], mm_map, w_raw, fs_hz=fs_hz, max_lag_samples=max_lag_samples, seed=seed)
            )

        m_sub, tr_rows, oof = aggregate_subject_oof_parts(subj_parts)
        m_sub["median_selected_alpha"] = float(np.median(selected_alphas))
        m_sub["n_train_subjects"] = 1
        m_sub["n_train_trials_per_fold"] = len(trials) - 1
        per_subject[sid] = m_sub
        all_trial_rows.extend(tr_rows)
        oof_by_subj[sid] = oof

    return {"protocol": "LOTO", "per_subject": per_subject, "trial_rows": all_trial_rows, "oof": oof_by_subj}


def run_lobo_ridge_protocol(
    subj_trials: Dict[str, List[PreparedRidgeTrial]],
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    fs_hz: float = 64.0,
    max_lag_samples: int = 16,
    seed: int = 44,
) -> Dict:
    subjects = sorted(subj_trials.keys(), key=lambda s: int(s[1:]))
    per_subject: Dict[str, Dict] = {}
    all_trial_rows: List[Dict] = []
    oof_by_subj: Dict[str, Dict[str, np.ndarray]] = {}

    for sid in subjects:
        trials = subj_trials[sid]
        block_ids = sorted({t.block_id for t in trials})
        if len(block_ids) < 3:
            raise ValueError(f"LOBO requires >= 3 contiguous story blocks in {sid}, got {len(block_ids)}")

        mm_map = _build_mm_partner_map(trials, seed=seed)
        subj_parts: List[Dict] = []
        selected_alphas: List[float] = []
        for te_b in block_ids:
            rem_blocks = [b for b in block_ids if b != te_b]
            inner_folds = []
            for va_b in rem_blocks:
                tr_in = [t for t in trials if t.block_id != te_b and t.block_id != va_b]
                va_in = [t for t in trials if t.block_id == va_b]
                inner_folds.append((tr_in, va_in))

            best_a = _select_alpha_inner_cv(inner_folds, alphas, fs_hz=fs_hz, max_lag_samples=max_lag_samples)
            selected_alphas.append(best_a)
            tr_blk = [t for t in trials if t.block_id != te_b]
            te_blk = [t for t in trials if t.block_id == te_b]
            w_raw, _, _, _ = solve_standardized_ridge_from_stats(tr_blk, alpha=best_a)
            subj_parts.extend(
                evaluate_test_trials_raw_parts(te_blk, mm_map, w_raw, fs_hz=fs_hz, max_lag_samples=max_lag_samples, seed=seed)
            )

        m_sub, tr_rows, oof = aggregate_subject_oof_parts(subj_parts)
        m_sub["n_blocks"] = len(block_ids)
        m_sub["median_selected_alpha"] = float(np.median(selected_alphas))
        per_subject[sid] = m_sub
        all_trial_rows.extend(tr_rows)
        oof_by_subj[sid] = oof

    return {"protocol": "LOBO", "per_subject": per_subject, "trial_rows": all_trial_rows, "oof": oof_by_subj}


# ─── Subject-Level Statistical Comparisons & Bootstrap CIs ────────────────────

def compute_subject_level_statistics(
    loso_res: Dict,
    loto_res: Dict,
    lobo_res: Dict,
    n_boot: int = 10000,
    seed: int = 44,
) -> Dict:
    subjects = sorted(loso_res["per_subject"].keys(), key=lambda s: int(s[1:]))
    rng = np.random.default_rng(seed)
    n_subj = len(subjects)

    def _ci(vals: np.ndarray) -> Tuple[float, float]:
        idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
        means = np.mean(vals[idx], axis=1)
        return round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)

    summary_by_proto = {}
    for name, res in (("LOSO", loso_res), ("LOTO", loto_res), ("LOBO", lobo_res)):
        metric_keys = [k for k, v in next(iter(res["per_subject"].values())).items() if isinstance(v, (int, float))]
        proto_stats = {}
        for k in metric_keys:
            arr = np.array([res["per_subject"][s][k] for s in subjects], dtype=np.float64)
            lo, hi = _ci(arr)
            proto_stats[k] = {
                "mean": round(float(np.mean(arr)), 2),
                "sd": round(float(np.std(arr, ddof=1)) if n_subj > 1 else 0.0, 2),
                "ci95": [lo, hi],
            }
        summary_by_proto[name] = proto_stats

    paired = {}
    pairs = [("LOTO_minus_LOSO", loto_res, loso_res), ("LOBO_minus_LOSO", lobo_res, loso_res), ("LOTO_minus_LOBO", loto_res, lobo_res)]
    for label, r_a, r_b in pairs:
        paired[label] = {}
        for metric in ("t1_5s_acc", "t1_5s_auroc", "trial_acc", "sticky_5s", "acc_10s", "acc_20s", "ctrl_time_shift_10s"):
            diffs = np.array([r_a["per_subject"][s][metric] - r_b["per_subject"][s][metric] for s in subjects], dtype=np.float64)
            lo, hi = _ci(diffs)
            nonzero = diffs[np.abs(diffs) > 1e-9]
            if len(nonzero) >= 5:
                w_stat, p_wil = stats.wilcoxon(nonzero)
            else:
                w_stat, p_wil = 0.0, 1.0
            t_stat, p_ttest = stats.ttest_rel(
                [r_a["per_subject"][s][metric] for s in subjects],
                [r_b["per_subject"][s][metric] for s in subjects],
            ) if n_subj >= 2 else (0.0, 1.0)
            paired[label][metric] = {
                "mean_diff": round(float(np.mean(diffs)), 2),
                "sd_diff": round(float(np.std(diffs, ddof=1)) if n_subj > 1 else 0.0, 2),
                "ci95_diff": [lo, hi],
                "positive_subjects": int(np.sum(diffs > 0.0)),
                "n_subjects": n_subj,
                "wilcoxon_p": round(float(p_wil), 6),
                "paired_t_p": round(float(p_ttest) if np.isfinite(p_ttest) else 1.0, 6),
                "per_subject_diff": {s: round(float(d), 2) for s, d in zip(subjects, diffs)},
            }

    return {"n_subjects": n_subj, "protocols": summary_by_proto, "paired_comparisons": paired}
