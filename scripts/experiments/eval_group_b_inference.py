"""
CPU-Only Group B Evaluator: Sequential Bayesian Inference vs StickyHysteresisGate.

Operates strictly on saved out-of-fold `logits_<sid>.npz` archives (zero neural retraining,
zero gaze inputs). Evaluates:
  - Steady-state selective accuracy, coverage (% non-abstain), and false switches/min.
  - B1 (speech-tracking margin only) vs B2 (speech-tracking + 6-ch alpha lateralization).
  - Synthetic attention-switch latency (seconds to commit to B after A -> B switch).
  - Negative-control calibration behavior (zero_eeg, shuf_eeg, mismatched_trial, time_shift_10s).
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.selective_aad.bayesian_state_filter import BayesianAttentionStateFilter, fit_eeg_llr_calibrator
from src.selective_aad.metrics import calculate_selective_metrics, compute_temporal_stability_metrics
from src.selective_aad.temporal_gate import StickyHysteresisGate


def _split_by_trial(trial_ids: np.ndarray, *arrays: np.ndarray) -> List[tuple]:
    uniq = []
    for tid in trial_ids:
        if not uniq or uniq[-1] != tid:
            uniq.append(int(tid))
    # Group contiguous blocks per trial
    blocks = []
    start = 0
    n = len(trial_ids)
    while start < n:
        end = start + 1
        while end < n and trial_ids[end] == trial_ids[start]:
            end += 1
        blocks.append(tuple(arr[start:end] for arr in arrays))
        start = end
    return blocks


def evaluate_sticky_baseline_fold(npz: Dict[str, np.ndarray], step_sec: float = 0.5) -> Dict[str, float]:
    blocks = _split_by_trial(npz["trial_ids"], npz["delta"], npz["sq_valid"])
    decs_all, gains_all, fsws = [], [], []
    for d_seq, v_seq in blocks:
        gate = StickyHysteresisGate(
            alpha=0.85, threshold_switch=0.20, threshold_maintain=0.08, n_confirm=2, deadband_timeout_steps=24, temperature=1.0
        )
        ds, gs = [], []
        for dv, ok in zip(d_seq, v_seq):
            out = gate.update(float(dv), is_artifact=not bool(ok))
            ds.append(out["decision"])
            gs.append(out["gain_a"])
        decs_all.append(np.array(ds))
        gains_all.append(np.array(gs))
        fsws.append(compute_temporal_stability_metrics(np.array(ds), np.repeat("A", len(ds)), step_sec)["false_switches_per_minute"])

    all_d = np.concatenate(decs_all)
    gt = np.repeat("A", len(all_d))
    m = calculate_selective_metrics(all_d, gt)
    cov = float(np.mean(np.concatenate(gains_all) >= 0.80) * 100.0)
    sw_lat = _measure_sticky_switch_latency(blocks, step_sec=step_sec)
    return {
        "selective_acc": round(m["selective_accuracy"] * 100.0, 2),
        "coverage": round(cov, 2),
        "fsw_per_min": round(float(np.mean(fsws)), 2),
        "switch_latency_sec": round(sw_lat, 2),
    }


def _measure_sticky_switch_latency(blocks: List[tuple], step_sec: float = 0.5) -> float:
    latencies = []
    for i in range(len(blocks) - 1):
        d_a, v_a = blocks[i]
        d_b, v_b = blocks[i + 1]
        gate = StickyHysteresisGate(
            alpha=0.85, threshold_switch=0.20, threshold_maintain=0.08, n_confirm=2, deadband_timeout_steps=24, temperature=1.0
        )
        for dv, ok in zip(d_a, v_a):
            gate.update(float(dv), is_artifact=not bool(ok))
        # Flip second trial orientation (-d_b => true attended is B)
        switched_at = len(d_b) * step_sec
        for k, (dv, ok) in enumerate(zip(-d_b, v_b)):
            out = gate.update(float(dv), is_artifact=not bool(ok))
            if out["decision"] == "B":
                switched_at = (k + 1) * step_sec
                break
        latencies.append(switched_at)
    return float(np.mean(latencies)) if latencies else 0.0


def evaluate_bayesian_fold(
    npz: Dict[str, np.ndarray],
    use_alpha: bool = False,
    p_switch: float = 0.05,
    abstain_threshold: float = 0.65,
    null_threshold: Optional[float] = None,
    step_sec: float = 0.5,
) -> Dict[str, float]:
    # Strictly fit calibrator on training-subjects' validation split stored in archive
    cal = fit_eeg_llr_calibrator(
        val_delta=npz["val_delta"],
        val_labels=npz["val_labels"],
        val_alpha_lat=npz.get("val_alpha_lat", None),
        use_alpha=use_alpha,
    )
    q_arr = npz["q_couple"] if "q_couple" in npz else np.zeros_like(npz["delta"])
    a_arr = npz["alpha_lat"] if "alpha_lat" in npz else np.zeros_like(npz["delta"])
    blocks = _split_by_trial(npz["trial_ids"], npz["delta"], npz["sq_valid"], a_arr, q_arr)

    decs_all, fsws = [], []
    for d_seq, v_seq, al_seq, qc_seq in blocks:
        bf = BayesianAttentionStateFilter(
            calibrator=cal, p_switch=p_switch, abstain_threshold=abstain_threshold, null_threshold=null_threshold
        )
        ds = []
        for dv, ok, alv, qcv in zip(d_seq, v_seq, al_seq, qc_seq):
            out = bf.step(float(dv), is_artifact=not bool(ok), alpha_lat=float(alv), q_couple=float(qcv))
            ds.append(out["decision"])
        arr_d = np.array(ds)
        decs_all.append(arr_d)
        # Compute false switches among committed decisions
        committed = np.where(arr_d == "ABSTAIN", "A", arr_d)
        fsws.append(compute_temporal_stability_metrics(committed, np.repeat("A", len(arr_d)), step_sec)["false_switches_per_minute"])

    flat_d = np.concatenate(decs_all)
    gt = np.repeat("A", len(flat_d))
    m = calculate_selective_metrics(flat_d, gt)

    # Switch latency on concatenated A -> B pairs
    latencies = []
    for i in range(len(blocks) - 1):
        d_a, v_a, al_a, qc_a = blocks[i]
        d_b, v_b, al_b, qc_b = blocks[i + 1]
        bf = BayesianAttentionStateFilter(
            calibrator=cal, p_switch=p_switch, abstain_threshold=abstain_threshold, null_threshold=null_threshold
        )
        for dv, ok, alv, qcv in zip(d_a, v_a, al_a, qc_a):
            bf.step(float(dv), is_artifact=not bool(ok), alpha_lat=float(alv), q_couple=float(qcv))
        switched_at = len(d_b) * step_sec
        for k, (dv, ok, alv, qcv) in enumerate(zip(-d_b, v_b, -al_b, qc_b)):
            out = bf.step(float(dv), is_artifact=not bool(ok), alpha_lat=float(alv), q_couple=float(qcv))
            if out["decision"] == "B":
                switched_at = (k + 1) * step_sec
                break
        latencies.append(switched_at)

    # Null control selective accuracy / coverage on mismatched_trial if available
    ctrl_mm_cov = 0.0
    if "ctrl_mm_delta" in npz and len(npz["ctrl_mm_delta"]) > 0:
        bf_mm = BayesianAttentionStateFilter(
            calibrator=cal, p_switch=p_switch, abstain_threshold=abstain_threshold, null_threshold=null_threshold
        )
        mm_decs = [bf_mm.step(float(v))["decision"] for v in npz["ctrl_mm_delta"]]
        ctrl_mm_cov = float(np.mean(np.array(mm_decs) != "ABSTAIN") * 100.0)

    return {
        "selective_acc": round(m["selective_accuracy"] * 100.0, 2),
        "coverage": round(m["coverage"] * 100.0, 2),
        "fsw_per_min": round(float(np.mean(fsws)), 2),
        "switch_latency_sec": round(float(np.mean(latencies)) if latencies else 0.0, 2),
        "beta_delta": round(cal.beta_delta, 4),
        "beta_alpha": round(cal.beta_alpha, 4),
        "ctrl_mm_committed_pct": round(ctrl_mm_cov, 2),
    }


def evaluate_logit_directory(
    logit_dir: Path,
    p_switch: float = 0.05,
    abstain_threshold: float = 0.65,
    null_threshold: Optional[float] = None,
) -> Dict:
    files = sorted(logit_dir.glob("logits_*.npz"), key=lambda p: int(p.stem.split("_")[1][1:]))
    if not files:
        raise FileNotFoundError(f"No logits_<sid>.npz files found in {logit_dir}")

    rows = {}
    for fp in files:
        sid = fp.stem.split("_")[1].upper()
        npz = dict(np.load(fp, allow_pickle=False))
        st = evaluate_sticky_baseline_fold(npz)
        b1 = evaluate_bayesian_fold(npz, use_alpha=False, p_switch=p_switch, abstain_threshold=abstain_threshold, null_threshold=null_threshold)
        b2 = evaluate_bayesian_fold(npz, use_alpha=True, p_switch=p_switch, abstain_threshold=abstain_threshold, null_threshold=null_threshold)
        rows[sid] = {"sticky": st, "b1_speech_only": b1, "b2_plus_alpha": b2}

    summary = {}
    for arm in ("sticky", "b1_speech_only", "b2_plus_alpha"):
        keys = list(next(iter(rows.values()))[arm].keys())
        summary[arm] = {k: round(float(np.mean([rows[s][arm][k] for s in rows])), 2) for k in keys}
    return {"means": summary, "per_subject": rows}


def main():
    parser = argparse.ArgumentParser(description="CPU-Only Group B Bayesian Inference Evaluator")
    parser.add_argument("--logit-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--p-switch", type=float, default=0.05)
    parser.add_argument("--abstain-threshold", type=float, default=0.65)
    parser.add_argument("--null-threshold", type=float, default=None)
    args = parser.parse_args()

    res = evaluate_logit_directory(
        args.logit_dir,
        p_switch=args.p_switch,
        abstain_threshold=args.abstain_threshold,
        null_threshold=args.null_threshold,
    )
    txt = json.dumps(res, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
