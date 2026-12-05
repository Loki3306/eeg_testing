"""
Verbatim training, spatial adaptation, streaming evaluation, and 4-tier benchmarking
pipeline extracted from ISEF_Project/scripts/verify_baseline/training/train_multiband_catcn.py.

Preserves exact:
- butter_lowpass_sosfilt
- train_subject_deep_adapter (Frobenius identity reg + convex shrinkage + Platt temperature)
- evaluate_streaming_trials (2 Hz rolling margins)
- evaluate_windows (5s / 10s / 20s + negative controls)
- train_and_evaluate_split (softplus focal margin loss + AdamW + LinearLR+CosineAnnealingLR + 4-tier eval)
"""

from __future__ import annotations
import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import signal
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from src.models.multiband_catcn import MultiBandCATCNDecoder
from src.models.spatial_adapter import SpatialEEGAdapter
from src.selective_aad.temporal_gate import SignalQualityMonitor, StickyHysteresisGate, BayesianHMMGate
from src.selective_aad.metrics import calculate_selective_metrics, compute_temporal_stability_metrics

FS = 64

BASELINE_5S = {
    "S1": 66.3, "S2": 67.4, "S3": 60.2, "S4": 64.5, "S5": 65.1,
    "S6": 54.4, "S7": 76.0, "S8": 72.6, "S9": 61.1, "S10": 63.2,
    "S11": 57.3, "S12": 66.8, "S13": 69.8, "S14": 66.5, "S15": 78.5,
    "S16": 60.7, "S17": 64.6, "S18": 66.7,
}


def butter_lowpass_sosfilt(data: np.ndarray, cutoff: float, fs: float, order: int = 2) -> np.ndarray:
    """Causal low-pass filter for multi-band audio envelopes along the time axis."""
    sos = signal.butter(order, cutoff, btype="low", fs=fs, output="sos")
    if data.ndim == 1:
        zi = signal.sosfilt_zi(sos) * (data[0] if len(data) > 0 else 0.0)
        out, _ = signal.sosfilt(sos, data, zi=zi)
        return out
    out = np.zeros_like(data)
    for b in range(data.shape[0]):
        zi = signal.sosfilt_zi(sos) * (data[b, 0] if data.shape[1] > 0 else 0.0)
        out[b], _ = signal.sosfilt(sos, data[b], zi=zi)
    return out


def evaluate_windows(
    model,
    eeg_list,
    ya_list,
    yb_list,
    window_samples,
    device,
    adapter=None,
    streaming_context: bool = False,
    control_mode: str = "true",
    seed: int = 44,
    batch_size: int = 256,
):
    """
    Evaluates non-overlapping windows across held-out test trials against ground truth attended stream A.
    Supports negative controls: 'true', 'zero_eeg', 'shuffled_eeg_time', 'swap_ab'.
    Batched with torch.inference_mode() to avoid batch_size=1 CUDA launch/sync stalls.
    """
    rng = np.random.default_rng(seed)

    if isinstance(model, (list, tuple)):
        for m in model:
            m.eval()
    else:
        model.eval()
    if adapter is not None:
        adapter.eval()

    win_e_all, win_a_all, win_b_all = [], [], []
    for eeg, ya, yb in zip(eeg_list, ya_list, yb_list):
        t_len = min(len(eeg), ya.shape[-1], yb.shape[-1])
        for s in range(0, t_len - window_samples + 1, window_samples):
            e = s + window_samples
            w_e = eeg[s:e].T.copy()
            w_a = ya[:, s:e].copy()
            w_b = yb[:, s:e].copy()
            if control_mode == "zero_eeg":
                w_e.fill(0.0)
            elif control_mode == "shuffled_eeg_time":
                perm = rng.permutation(w_e.shape[-1])
                w_e = w_e[:, perm]
            elif control_mode == "swap_ab":
                w_a, w_b = w_b, w_a
            win_e_all.append(w_e)
            win_a_all.append(w_a)
            win_b_all.append(w_b)

    total_wins = len(win_e_all)
    if total_wins == 0:
        return 50.0, 0

    arr_e = np.stack(win_e_all, axis=0)
    arr_a = np.stack(win_a_all, axis=0)
    arr_b = np.stack(win_b_all, axis=0)

    deltas_all = []
    with torch.inference_mode():
        for i in range(0, total_wins, batch_size):
            sl = slice(i, i + batch_size)
            w_e = torch.from_numpy(arr_e[sl]).float().to(device, non_blocking=True)
            w_a = torch.from_numpy(arr_a[sl]).float().to(device, non_blocking=True)
            w_b = torch.from_numpy(arr_b[sl]).float().to(device, non_blocking=True)
            if adapter is not None:
                w_e = adapter(w_e)
            if isinstance(model, (list, tuple)):
                deltas = [m(w_e, w_a, w_b)[0] for m in model]
                delta = torch.stack(deltas).mean(dim=0)
            else:
                delta, _, _ = model(w_e, w_a, w_b)
            deltas_all.append(delta.detach().cpu().numpy())

    vals = np.concatenate(deltas_all, axis=0)
    correct_wins = float(np.sum(np.where(np.abs(vals) < 1e-6, 0.5, (vals > 0.0).astype(np.float64))))
    return (correct_wins / total_wins) * 100.0, total_wins


def train_subject_deep_adapter(
    base_model: nn.Module,
    calib_eeg: List[np.ndarray],
    calib_ya: List[np.ndarray],
    calib_yb: List[np.ndarray],
    calib_dir: Optional[List[float]] = None,
    cal_dir: Optional[List[float]] = None,
    win_samples: int = 320,
    hop_samples: int = 64,
    device: torch.device = torch.device("cpu"),
    epochs: int = 15,
    lr: float = 1e-3,
    deep_lr: float = 5e-4,
    l2_identity: float = 0.05,
    n_channels: int = 8,
    deep_adapt: bool = False,
) -> Tuple[SpatialEEGAdapter, float]:
    """Trains SpatialEEGAdapter with Frobenius identity regularization and convex shrinkage."""
    if calib_dir is None and cal_dir is not None:
        calib_dir = cal_dir

    adapter = SpatialEEGAdapter(channels=n_channels).to(device)
    if not calib_eeg:
        return adapter, 1.0

    x_list, ya_list, yb_list, d_list = [], [], [], []
    for tr_i, (eeg, ya, yb) in enumerate(zip(calib_eeg, calib_ya, calib_yb)):
        cur_d = calib_dir[tr_i] if calib_dir is not None and tr_i < len(calib_dir) else 1.0
        min_len = min(len(eeg), ya.shape[-1], yb.shape[-1])
        s = 0
        while s + win_samples <= min_len:
            e = s + win_samples
            w_e = eeg[s:e]
            w_ya = ya[:, s:e]
            w_yb = yb[:, s:e]
            w_e_std = (w_e - np.mean(w_e, axis=0, keepdims=True)) / (np.std(w_e, axis=0, keepdims=True) + 1e-8)
            w_ya_std = (w_ya - np.mean(w_ya, axis=-1, keepdims=True)) / (np.std(w_ya, axis=-1, keepdims=True) + 1e-8)
            w_yb_std = (w_yb - np.mean(w_yb, axis=-1, keepdims=True)) / (np.std(w_yb, axis=-1, keepdims=True) + 1e-8)
            x_list.append(w_e_std.T)
            ya_list.append(w_ya_std)
            yb_list.append(w_yb_std)
            d_list.append(cur_d)
            s += hop_samples

    if not x_list:
        return adapter, 1.0

    x_arr = np.stack(x_list, axis=0)
    ya_arr = np.stack(ya_list, axis=0)
    yb_arr = np.stack(yb_list, axis=0)
    d_arr = np.array(d_list, dtype=np.float32)
    N = len(x_arr)

    x_aug = np.concatenate([x_arr, x_arr], axis=0)
    c1_aug = np.concatenate([ya_arr, yb_arr], axis=0)
    c2_aug = np.concatenate([yb_arr, ya_arr], axis=0)
    labels_aug = np.concatenate([np.ones(N, dtype=np.float32), np.zeros(N, dtype=np.float32)], axis=0)
    d_aug = np.concatenate([d_arr, d_arr], axis=0)

    ds = TensorDataset(
        torch.from_numpy(x_aug).float(),
        torch.from_numpy(c1_aug).float(),
        torch.from_numpy(c2_aug).float(),
        torch.from_numpy(labels_aug).float(),
        torch.from_numpy(d_aug).float(),
    )
    loader = DataLoader(ds, batch_size=min(32, len(ds)), shuffle=True)

    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad = False

    deep_params = []
    f1_init, band_init = None, None
    if deep_adapt:
        if hasattr(base_model, "eeg_encoder") and hasattr(base_model.eeg_encoder, "sinc_net"):
            sn = base_model.eeg_encoder.sinc_net
            sn.f1_raw.requires_grad = True
            sn.band_raw.requires_grad = True
            f1_init = sn.f1_raw.detach().clone()
            band_init = sn.band_raw.detach().clone()
            deep_params.extend([sn.f1_raw, sn.band_raw])
        if hasattr(base_model, "spatial_head") and base_model.spatial_head is not None:
            for p in base_model.spatial_head.parameters():
                p.requires_grad = True
                deep_params.append(p)

    param_groups = [{"params": adapter.parameters(), "lr": lr, "weight_decay": 1e-4}]
    if deep_params:
        param_groups.append({"params": deep_params, "lr": deep_lr, "weight_decay": 1e-4})
    optimizer = optim.AdamW(param_groups)

    adapter.train()
    for _ in range(epochs):
        for bx, bya, byb, blab, bd in loader:
            bx, bya, byb, blab, bd = bx.to(device), bya.to(device), byb.to(device), blab.to(device), bd.to(device)
            optimizer.zero_grad(set_to_none=True)
            bx_adapted = adapter(bx)
            if deep_adapt and hasattr(base_model, "spatial_head") and base_model.spatial_head is not None:
                res = base_model(bx_adapted, bya, byb, return_spatial=True)
                if len(res) == 4:
                    delta, _, _, s_dir = res
                    loss_spatial = F.binary_cross_entropy_with_logits(s_dir, bd)
                else:
                    delta, _, _ = res[:3]
                    loss_spatial = 0.0
            else:
                delta, _, _ = base_model(bx_adapted, bya, byb)
                loss_spatial = 0.0

            loss_task = F.binary_cross_entropy_with_logits(delta, blab)
            loss_reg = l2_identity * adapter.identity_regularization_loss()
            loss_sinc = 0.0
            if f1_init is not None and band_init is not None:
                sn = base_model.eeg_encoder.sinc_net
                loss_sinc = 0.05 * ((sn.f1_raw - f1_init).pow(2).sum() + (sn.band_raw - band_init).pow(2).sum())
            loss = loss_task + loss_reg + loss_sinc + 0.15 * loss_spatial
            loss.backward()
            optimizer.step()

    W_trained = adapter.proj.weight.data.clone()
    eye = torch.eye(n_channels, device=device).unsqueeze(-1)
    best_lam, best_loss, best_acc = 0.0, float("inf"), -1.0
    adapter.eval()
    with torch.no_grad():
        for lam in [0.0, 0.25, 0.5, 0.75, 1.0]:
            adapter.proj.weight.data.copy_((1.0 - lam) * eye + lam * W_trained)
            cur_loss, cur_correct, n_tot = 0.0, 0, 0
            for bx, bya, byb, blab, _ in loader:
                bx, bya, byb, blab = bx.to(device), bya.to(device), byb.to(device), blab.to(device)
                d, _, _ = base_model(adapter(bx), bya, byb)
                cur_loss += F.binary_cross_entropy_with_logits(d, blab, reduction="sum").item()
                cur_correct += int(((d > 0.0) == (blab > 0.5)).sum().item())
                n_tot += bx.size(0)
            acc = cur_correct / max(1, n_tot)
            if acc > best_acc or (abs(acc - best_acc) < 1e-4 and cur_loss < best_loss):
                best_acc, best_loss, best_lam = acc, cur_loss, lam

    adapter.proj.weight.data.copy_((1.0 - best_lam) * eye + best_lam * W_trained)

    cal_margins = []
    with torch.no_grad():
        for bx, bya, byb, _, _ in loader:
            bx, bya, byb = bx.to(device), bya.to(device), byb.to(device)
            d, _, _ = base_model(adapter(bx), bya, byb)
            cal_margins.extend(d.cpu().numpy().tolist())
    cal_m = np.array(cal_margins)
    cal_std = float(np.std(cal_m)) if len(cal_m) > 1 else 1.0
    cal_temp = float(np.clip(cal_std, 0.6, 2.0))
    return adapter, cal_temp


def evaluate_streaming_trials(
    model: nn.Module,
    adapter: Optional[SpatialEEGAdapter],
    eeg_list: List[np.ndarray],
    ya_list: List[np.ndarray],
    yb_list: List[np.ndarray],
    dir_list: Optional[List[float]] = None,
    spatial_weight: float = 0.0,
    window_sec: float = 5.0,
    step_sec: float = 0.5,
    fs: float = 64.0,
    device: torch.device = torch.device("cpu"),
):
    """Extracts 2 Hz rolling-window margins on sequential test trials."""
    if isinstance(model, (list, tuple)):
        for m in model:
            m.eval()
    else:
        model.eval()
    if adapter is not None:
        adapter.eval()

    window_samples = int(window_sec * fs)
    step_samples = int(step_sec * fs)
    trials_margins, trials_labels, trials_raw_eeg = [], [], []

    with torch.inference_mode():
        for tr_idx, (eeg, ya, yb) in enumerate(zip(eeg_list, ya_list, yb_list)):
            t_len = min(len(eeg), ya.shape[-1], yb.shape[-1])
            cur_dir = dir_list[tr_idx] if dir_list is not None and tr_idx < len(dir_list) else 1.0
            pos_A = 1.0 if cur_dir > 0.5 else -1.0

            win_e, win_a, win_b, raw_e = [], [], [], []
            curr_start = 0
            while curr_start + window_samples <= t_len:
                curr_end = curr_start + window_samples
                w_e = eeg[curr_start:curr_end]
                w_a = ya[:, curr_start:curr_end]
                w_b = yb[:, curr_start:curr_end]
                raw_e.append(w_e)
                w_e_std = (w_e - np.mean(w_e, axis=0, keepdims=True)) / (np.std(w_e, axis=0, keepdims=True) + 1e-8)
                w_a_std = (w_a - np.mean(w_a, axis=-1, keepdims=True)) / (np.std(w_a, axis=-1, keepdims=True) + 1e-8)
                w_b_std = (w_b - np.mean(w_b, axis=-1, keepdims=True)) / (np.std(w_b, axis=-1, keepdims=True) + 1e-8)
                win_e.append(w_e_std.T)
                win_a.append(w_a_std)
                win_b.append(w_b_std)
                curr_start += step_samples

            if win_e:
                t_e = torch.from_numpy(np.stack(win_e)).float().to(device, non_blocking=True)
                t_a = torch.from_numpy(np.stack(win_a)).float().to(device, non_blocking=True)
                t_b = torch.from_numpy(np.stack(win_b)).float().to(device, non_blocking=True)
                if adapter is not None:
                    t_e = adapter(t_e)
                if isinstance(model, (list, tuple)):
                    ds = [m(t_e, t_a, t_b)[0] for m in model]
                    d = torch.stack(ds).mean(dim=0)
                elif spatial_weight > 0.0 and hasattr(model, "spatial_head") and model.spatial_head is not None:
                    res = model(t_e, t_a, t_b, return_spatial=True)
                    if len(res) == 4:
                        d, _, _, s_dir = res
                        d = d + spatial_weight * (pos_A * s_dir)
                    else:
                        d, _, _ = res[:3]
                else:
                    d, _, _ = model(t_e, t_a, t_b)

                m_vals = d.detach().cpu().numpy().tolist()
                trials_margins.append(np.array(m_vals, dtype=np.float64))
                trials_labels.append(np.ones(len(m_vals), dtype=np.int64))
                trials_raw_eeg.append(raw_e)

    return trials_margins, trials_labels, trials_raw_eeg


def load_checkpoint_into_model(model: nn.Module, ckpt_path: Path, device: torch.device) -> Tuple[int, int]:
    st = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model_state_dict" in st:
        st = st["model_state_dict"]
    if any(k.startswith("model.") for k in st.keys()) and not any(k.startswith("model.") for k in model.state_dict().keys()):
        st = {k[6:]: v for k, v in st.items()}
    elif not any(k.startswith("model.") for k in st.keys()) and any(k.startswith("model.") for k in model.state_dict().keys()):
        st = {f"model.{k}": v for k, v in st.items()}
    missing, unexpected = model.load_state_dict(st, strict=True)
    return len(missing), len(unexpected)


def _build_bank_indices(trials: List[Dict], win_smp: int, hop_smp: int, device: torch.device):
    gids, aids, bids, starts = [], [], [], []
    for tr in trials:
        for s in range(0, tr["min_len"] - win_smp + 1, hop_smp):
            gids.append(tr["gid"])
            aids.append(tr["aid"])
            bids.append(tr["bid"])
            starts.append(s)
    if not gids:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, empty, empty
    return (
        torch.tensor(gids, dtype=torch.long, device=device),
        torch.tensor(aids, dtype=torch.long, device=device),
        torch.tensor(bids, dtype=torch.long, device=device),
        torch.tensor(starts, dtype=torch.long, device=device),
    )


def _gather_from_bank(eeg_bank, audio_bank, g_idx, a_idx, b_idx, s_idx, t_off):
    t_idx = s_idx.unsqueeze(1) + t_off  # (B, T)
    bx = eeg_bank[g_idx.unsqueeze(1), t_idx].permute(0, 2, 1).contiguous()
    bya = audio_bank[a_idx.unsqueeze(1), :, t_idx].permute(0, 2, 1).contiguous()
    byb = audio_bank[b_idx.unsqueeze(1), :, t_idx].permute(0, 2, 1).contiguous()
    return bx, bya, byb


def train_and_evaluate_split(
    X_tr: np.ndarray,
    YA_tr: np.ndarray,
    YB_tr: np.ndarray,
    DIR_tr: np.ndarray,
    X_va: np.ndarray,
    YA_va: np.ndarray,
    YB_va: np.ndarray,
    DIR_va: np.ndarray,
    subject_test_data: Dict[str, Tuple],
    args,
    device: torch.device,
    save_ckpt_path: Optional[Path] = None,
    gpu_bank_bundle: Optional[Dict] = None,
) -> Tuple[Dict, Dict]:
    """Runs exact NeuroConformer-v4 training (or eval_only) and 4-tier evaluation + negative controls."""
    use_bank = gpu_bank_bundle is not None
    if use_bank:
        actual_eeg_channels = int(gpu_bank_bundle["eeg_bank"].shape[-1])
        audio_in_channels = int(gpu_bank_bundle["audio_bank"].shape[1])
    else:
        actual_eeg_channels = X_tr.shape[1] if len(X_tr) > 0 else next(iter(subject_test_data.values()))[0][0].shape[-1]
        audio_in_channels = YA_tr.shape[1] if len(YA_tr) > 0 else next(iter(subject_test_data.values()))[1][0].shape[0]

    model = MultiBandCATCNDecoder(
        eeg_channels=actual_eeg_channels,
        audio_bands=audio_in_channels,
        hidden_dim=args.hidden_dim,
        min_lag_samples=args.min_lag_samples,
        max_lag_samples=args.max_lag_samples,
        head_type=args.head_type,
        dropout=args.dropout,
        head_dropout=args.head_dropout,
        use_sinc=args.use_sinc,
        arch=args.arch,
        subsample_stride=args.subsample_stride,
    ).to(device)

    if args.checkpoint_path:
        ckpt_p = Path(args.checkpoint_path)
        miss, unexp = load_checkpoint_into_model(model, ckpt_p, device)
        print(f"[CHECKPOINT] Strict load {ckpt_p.name}: missing={miss}, unexpected={unexp}")

    best_val_acc, best_val_loss = 0.0, float("inf")
    best_weights = deepcopy(model.state_dict())
    prof = {
        "index_build_sec": 0.0,
        "train_sec": 0.0,
        "val_sec": 0.0,
        "ckpt_save_sec": 0.0,
        "eval_streaming_sec": 0.0,
        "eval_sticky_sec": 0.0,
        "eval_windows_sec": 0.0,
        "epochs_run": 0,
        "n_train_windows": 0,
        "n_val_windows": 0,
        "batches_per_epoch": 0,
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if not args.eval_only:
        use_cuda = device.type == "cuda"
        if use_bank:
            t_idx0 = time.perf_counter()
            win_smp = int(gpu_bank_bundle["win_smp"])
            hop_smp = int(gpu_bank_bundle["hop_smp"])
            g_tr, a_tr, b_tr, s_tr = _build_bank_indices(gpu_bank_bundle["tr_trials"], win_smp, hop_smp, device)
            g_va, a_va, b_va, s_va = _build_bank_indices(gpu_bank_bundle["va_trials"], win_smp, hop_smp, device)
            t_off = torch.arange(win_smp, device=device).unsqueeze(0)
            n_tr_tot, n_va_tot = len(g_tr), len(g_va)
            prof["index_build_sec"] = round(time.perf_counter() - t_idx0, 4)
            prof["n_train_windows"] = n_tr_tot
            prof["n_val_windows"] = n_va_tot
            prof["batches_per_epoch"] = (n_tr_tot + args.batch_size - 1) // args.batch_size
        else:
            train_ds = TensorDataset(
                torch.from_numpy(X_tr).float(),
                torch.from_numpy(YA_tr).float(),
                torch.from_numpy(YB_tr).float(),
                torch.from_numpy(DIR_tr).float(),
            )
            val_ds = TensorDataset(
                torch.from_numpy(X_va).float(),
                torch.from_numpy(YA_va).float(),
                torch.from_numpy(YB_va).float(),
                torch.from_numpy(DIR_va).float(),
            )
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2 if use_cuda else 0, pin_memory=use_cuda)
            val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2 if use_cuda else 0, pin_memory=use_cuda)
            prof["n_train_windows"] = len(train_ds)
            prof["n_val_windows"] = len(val_ds)
            prof["batches_per_epoch"] = len(train_loader)

        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        if args.arch in ["conformer", "neuroconformer"] and args.epochs > 1:
            warmup_sched = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.33, end_factor=1.0, total_iters=1)
            cosine_sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - 1), eta_min=1e-5)
            scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[1])
        else:
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed)

        epochs_no_improve = 0
        for epoch in range(1, args.epochs + 1):
            t_ep = time.time()
            t_tr0 = time.perf_counter()
            model.train()
            tr_loss_t = torch.zeros((), device=device)
            tr_corr_t = torch.zeros((), dtype=torch.long, device=device)
            n_tr = 0

            if use_bank:
                perm = torch.randperm(n_tr_tot, generator=gen, device=device)
                batch_iter = (
                    _gather_from_bank(
                        gpu_bank_bundle["eeg_bank"],
                        gpu_bank_bundle["audio_bank"],
                        g_tr[perm[b0:b0 + args.batch_size]],
                        a_tr[perm[b0:b0 + args.batch_size]],
                        b_tr[perm[b0:b0 + args.batch_size]],
                        s_tr[perm[b0:b0 + args.batch_size]],
                        t_off,
                    )
                    for b0 in range(0, n_tr_tot, args.batch_size)
                )
            else:
                batch_iter = (
                    (bx.to(device, non_blocking=True), bya.to(device, non_blocking=True), byb.to(device, non_blocking=True))
                    for bx, bya, byb, _ in train_loader
                )

            for bx, bya, byb in batch_iter:
                if args.subband_mask_prob > 0 and np.random.rand() < args.subband_mask_prob:
                    mb = np.random.randint(0, audio_in_channels)
                    if not use_bank:
                        bya, byb = bya.clone(), byb.clone()
                    bya[:, mb, :], byb[:, mb, :] = 0.0, 0.0
                if args.time_mask_prob > 0 and np.random.rand() < args.time_mask_prob:
                    t_ml = int(0.25 * FS)
                    t_s = np.random.randint(0, max(1, bx.size(-1) - t_ml))
                    if not use_bank:
                        bya, byb = bya.clone(), byb.clone()
                    bya[:, :, t_s:t_s + t_ml], byb[:, :, t_s:t_s + t_ml] = 0.0, 0.0
                if args.channel_mask_prob > 0 and np.random.rand() < args.channel_mask_prob:
                    mc = np.random.randint(0, bx.size(1))
                    if not use_bank:
                        bx = bx.clone()
                    bx[:, mc, :] = 0.0

                swap = torch.rand(bx.size(0), device=device) > 0.5
                c1 = torch.where(swap[:, None, None], byb, bya)
                c2 = torch.where(swap[:, None, None], bya, byb)
                target_sign = torch.where(swap, -1.0, 1.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    delta, (_, _), _ = model(bx, c1, c2)
                    p_correct = torch.sigmoid((target_sign * delta) / args.loss_temp)
                    focal_w = torch.clamp(1.0 - p_correct, min=0.15, max=1.0)
                    loss = (focal_w * args.loss_temp * F.softplus((args.margin - target_sign * delta) / args.loss_temp)).mean()

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

                tr_loss_t += loss.detach() * bx.size(0)
                tr_corr_t += ((target_sign * delta.detach()) > 0).sum()
                n_tr += bx.size(0)

            train_loss = float(tr_loss_t.item())
            train_correct = int(tr_corr_t.item())
            prof["train_sec"] += time.perf_counter() - t_tr0

            scheduler.step()
            t_va0 = time.perf_counter()
            model.eval()
            va_loss_t = torch.zeros((), device=device)
            va_corr_t = torch.zeros((), dtype=torch.long, device=device)
            n_va = 0

            if use_bank:
                val_iter = (
                    _gather_from_bank(
                        gpu_bank_bundle["eeg_bank"],
                        gpu_bank_bundle["audio_bank"],
                        g_va[b0:b0 + args.batch_size],
                        a_va[b0:b0 + args.batch_size],
                        b_va[b0:b0 + args.batch_size],
                        s_va[b0:b0 + args.batch_size],
                        t_off,
                    )
                    for b0 in range(0, n_va_tot, args.batch_size)
                )
            else:
                val_iter = (
                    (bx.to(device, non_blocking=True), bya.to(device, non_blocking=True), byb.to(device, non_blocking=True))
                    for bx, bya, byb, _ in val_loader
                )

            with torch.inference_mode():
                for bx, bya, byb in val_iter:
                    with torch.amp.autocast("cuda", enabled=use_cuda):
                        delta, (_, _), _ = model(bx, bya, byb)
                        p_correct = torch.sigmoid(delta / args.loss_temp)
                        focal_w = torch.clamp(1.0 - p_correct, min=0.15, max=1.0)
                        v_loss = (focal_w * args.loss_temp * F.softplus((args.margin - delta) / args.loss_temp)).mean()
                    va_loss_t += v_loss.detach() * bx.size(0)
                    va_corr_t += (delta.detach() > 0).sum()
                    n_va += bx.size(0)

            val_loss = float(va_loss_t.item())
            val_correct = int(va_corr_t.item())
            prof["val_sec"] += time.perf_counter() - t_va0
            prof["epochs_run"] = epoch

            avg_va_loss = val_loss / max(1, n_va)
            va_acc = (val_correct / max(1, n_va)) * 100.0
            is_best = (va_acc > best_val_acc) or (abs(va_acc - best_val_acc) < 1e-4 and avg_va_loss < best_val_loss)
            if is_best:
                best_val_acc, best_val_loss = va_acc, avg_va_loss
                best_weights = deepcopy(model.state_dict())
                epochs_no_improve = 0
                if save_ckpt_path is not None:
                    t_ck0 = time.perf_counter()
                    save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(best_weights, save_ckpt_path)
                    prof["ckpt_save_sec"] += time.perf_counter() - t_ck0
            else:
                epochs_no_improve += 1

            print(f"  Epoch [{epoch:02d}/{args.epochs:02d}] | Train: {train_loss/max(1,n_tr):.4f} ({train_correct/max(1,n_tr)*100:5.1f}%) | Val: {avg_va_loss:.4f} ({va_acc:5.1f}%) | {time.time()-t_ep:.1f}s")
            if args.patience > 0 and epochs_no_improve >= args.patience:
                print(f"  [EARLY STOP] Epoch {epoch} (best Val Acc: {best_val_acc:.1f}%)")
                break

    model.load_state_dict(best_weights)
    model.eval()

    win_5s_smp = int(args.window_sec * FS)
    win_10s_smp = int(10.0 * FS)
    win_20s_smp = int(20.0 * FS)
    sq_monitor = SignalQualityMonitor()

    subject_results = {}
    for sub_name, (te_eeg, te_ya, te_yb, te_dir, cal_eeg, cal_ya, cal_yb, cal_dir) in subject_test_data.items():
        t_es0 = time.perf_counter()
        zs_margins, zs_labels, _ = evaluate_streaming_trials(
            model, None, te_eeg, te_ya, te_yb, dir_list=te_dir, spatial_weight=0.0,
            window_sec=args.window_sec, step_sec=args.gate_step_sec, fs=FS, device=device,
        )
        flat_zs_m = np.concatenate(zs_margins)
        flat_zs_l = np.concatenate(zs_labels)
        gt_test_str = np.where(flat_zs_l == 1, "A", "B")
        t1_preds = np.where(flat_zs_m >= 0, "A", "B")
        t1_acc = calculate_selective_metrics(t1_preds, gt_test_str)["selective_accuracy"] * 100.0
        t1_fsw = float(np.mean([
            compute_temporal_stability_metrics(np.where(m >= 0, "A", "B"), np.where(l == 1, "A", "B"), args.gate_step_sec)["false_switches_per_minute"]
            for m, l in zip(zs_margins, zs_labels)
        ]))

        orig_state = deepcopy(model.state_dict())
        if args.adapt and cal_eeg:
            adapter, cal_temp = train_subject_deep_adapter(
                model, cal_eeg, cal_ya, cal_yb, calib_dir=cal_dir,
                win_samples=win_5s_smp, hop_samples=int(args.hop_sec * FS), device=device,
                epochs=args.calib_epochs, lr=args.calib_lr, deep_lr=args.deep_adapt_lr,
                l2_identity=args.l2_identity, n_channels=actual_eeg_channels, deep_adapt=args.deep_adapt,
            )
        else:
            adapter, cal_temp = SpatialEEGAdapter(channels=actual_eeg_channels).to(device), 1.0

        ad_margins, ad_labels, ad_raw_eeg = evaluate_streaming_trials(
            model, adapter, te_eeg, te_ya, te_yb, dir_list=te_dir, spatial_weight=args.spatial_weight,
            window_sec=args.window_sec, step_sec=args.gate_step_sec, fs=FS, device=device,
        )
        model.load_state_dict(orig_state)

        flat_ad_m = np.concatenate(ad_margins)
        t2_preds = np.where(flat_ad_m >= 0, "A", "B")
        t2_acc = calculate_selective_metrics(t2_preds, gt_test_str)["selective_accuracy"] * 100.0
        t2_fsw = float(np.mean([
            compute_temporal_stability_metrics(np.where(m >= 0, "A", "B"), np.where(l == 1, "A", "B"), args.gate_step_sec)["false_switches_per_minute"]
            for m, l in zip(ad_margins, ad_labels)
        ]))

        leaky_trials = []
        for m_seq in ad_margins:
            l_seq, r_m = np.zeros_like(m_seq), 0.0
            for k, val in enumerate(m_seq):
                r_m = args.leaky_gamma * r_m + val
                l_seq[k] = r_m
            leaky_trials.append(l_seq)
        flat_leaky = np.concatenate(leaky_trials)
        leaky_acc = calculate_selective_metrics(np.where(flat_leaky >= 0, "A", "B"), gt_test_str)["selective_accuracy"] * 100.0
        leaky_fsw = float(np.mean([
            compute_temporal_stability_metrics(np.where(lm >= 0, "A", "B"), np.where(l == 1, "A", "B"), args.gate_step_sec)["false_switches_per_minute"]
            for lm, l in zip(leaky_trials, ad_labels)
        ]))

        t3_dec_list, t3_gains = [], []
        t_st0 = time.perf_counter()
        for m_seq, eeg_trial in zip(ad_margins, ad_raw_eeg):
            gate = StickyHysteresisGate(
                alpha=args.gate_alpha,
                threshold_switch=args.gate_switch * cal_temp,
                threshold_maintain=args.gate_maintain * cal_temp,
                n_confirm=2,
                deadband_timeout_steps=24,
                temperature=cal_temp,
            )
            decs, gains = [], []
            for v, w_eeg in zip(m_seq, eeg_trial):
                sq = sq_monitor.check_eeg_window(w_eeg)
                out = gate.update(v, is_artifact=not sq["is_valid"])
                decs.append(out["decision"])
                gains.append(out["gain_a"])
            t3_dec_list.append(np.array(decs))
            t3_gains.append(np.array(gains))

        m_t3 = calculate_selective_metrics(np.concatenate(t3_dec_list), gt_test_str)
        t3_acc = m_t3["selective_accuracy"] * 100.0 if m_t3["accepted_count"] > 0 else t2_acc
        t3_cov = float(np.mean(np.concatenate(t3_gains) >= 0.80) * 100.0)
        t3_fsw = float(np.mean([
            compute_temporal_stability_metrics(d, np.where(l == 1, "A", "B"), args.gate_step_sec)["false_switches_per_minute"]
            for d, l in zip(t3_dec_list, ad_labels)
        ]))

        t_ew0 = time.perf_counter()
        prof["eval_sticky_sec"] += t_ew0 - t_st0
        prof["eval_streaming_sec"] += t_st0 - t_es0
        acc_5s_iso, _ = evaluate_windows(model, te_eeg, te_ya, te_yb, win_5s_smp, device, adapter=adapter, control_mode="true")
        acc_10s, _ = evaluate_windows(model, te_eeg, te_ya, te_yb, win_10s_smp, device, adapter=adapter, control_mode="true")
        acc_20s, _ = evaluate_windows(model, te_eeg, te_ya, te_yb, win_20s_smp, device, adapter=adapter, control_mode="true")
        acc_zero, _ = evaluate_windows(model, te_eeg, te_ya, te_yb, win_5s_smp, device, adapter=adapter, control_mode="zero_eeg")
        acc_shuf, _ = evaluate_windows(model, te_eeg, te_ya, te_yb, win_5s_smp, device, adapter=adapter, control_mode="shuffled_eeg_time")
        acc_swap, _ = evaluate_windows(model, te_eeg, te_ya, te_yb, win_5s_smp, device, adapter=adapter, control_mode="swap_ab")
        prof["eval_windows_sec"] += time.perf_counter() - t_ew0

        # Symmetric 2AFC Precision / Recall / F1 / Confusion Matrix for Tier 2 (Adapted 5s)
        y_true_sym = np.concatenate([np.ones(len(flat_ad_m), dtype=int), np.zeros(len(flat_ad_m), dtype=int)])
        y_pred_sym = np.concatenate([(flat_ad_m >= 0).astype(int), (-flat_ad_m >= 0).astype(int)])
        prec_c, rec_c, f1_c, _ = precision_recall_fscore_support(y_true_sym, y_pred_sym, labels=[0, 1], average=None, zero_division=0)
        cm = confusion_matrix(y_true_sym, y_pred_sym, labels=[0, 1]).tolist()

        # Collect raw per-window probabilities for this subject
        if not hasattr(train_and_evaluate_split, "_raw_rows"):
            train_and_evaluate_split._raw_rows = []
        for tr_i, m_seq in enumerate(ad_margins):
            for w_i, m_val in enumerate(m_seq):
                prob_a = float(1.0 / (1.0 + np.exp(-np.clip(m_val, -30.0, 30.0))))
                train_and_evaluate_split._raw_rows.append({
                    "subject": sub_name,
                    "trial_idx_in_test": tr_i,
                    "win_idx": w_i,
                    "margin_delta": float(m_val),
                    "prob_attended": prob_a,
                    "pred": "A" if m_val >= 0 else "B",
                    "correct": int(m_val >= 0),
                })

        subject_results[sub_name] = {
            "tier1_zero_shot_5s": round(t1_acc, 2),
            "tier1_false_switches_5s": round(t1_fsw, 2),
            "tier2_adapted_5s": round(t2_acc, 2),
            "tier2_false_switches_5s": round(t2_fsw, 2),
            "tier3_leaky_contin_5s": round(leaky_acc, 2),
            "tier3_leaky_false_switches_5s": round(leaky_fsw, 2),
            "tier4_sticky_gated_5s": round(t3_acc, 2),
            "tier4_useful_boost_cov": round(t3_cov, 2),
            "tier4_false_switches_5s": round(t3_fsw, 2),
            "acc_5s_isolated": round(acc_5s_iso, 2),
            "multiscale_10s": round(acc_10s, 2),
            "multiscale_20s": round(acc_20s, 2),
            "precision_class0_5s": round(float(prec_c[0]) * 100.0, 2),
            "precision_class1_5s": round(float(prec_c[1]) * 100.0, 2),
            "recall_class0_5s": round(float(rec_c[0]) * 100.0, 2),
            "recall_class1_5s": round(float(rec_c[1]) * 100.0, 2),
            "f1_class0_5s": round(float(f1_c[0]) * 100.0, 2),
            "f1_class1_5s": round(float(f1_c[1]) * 100.0, 2),
            "confusion_matrix_5s": cm,
            "ctrl_zero_eeg_5s": round(acc_zero, 2),
            "ctrl_shuf_eeg_5s": round(acc_shuf, 2),
            "ctrl_swap_ab_5s": round(acc_swap, 2),
            "baseline_5s": BASELINE_5S.get(sub_name, 65.7),
        }
        print(
            f"  {sub_name:<4s} | T1={t1_acc:5.1f}% | T2={t2_acc:5.1f}% | Leaky={leaky_acc:5.1f}% ({leaky_fsw:.2f}/m) | "
            f"Sticky={t3_acc:5.1f}% ({t3_fsw:.2f}/m) | 10s={acc_10s:5.1f}% | 20s={acc_20s:5.1f}% | "
            f"Zero={acc_zero:5.1f}% | Shuf={acc_shuf:5.1f}% | Swap={acc_swap:5.1f}%"
        )

    scalar_keys = [k for k, v in next(iter(subject_results.values())).items() if not isinstance(v, list)]
    means = {k: round(float(np.mean([v[k] for v in subject_results.values()])), 2) for k in scalar_keys}
    total_cm = np.sum([np.array(v["confusion_matrix_5s"]) for v in subject_results.values()], axis=0).tolist()
    raw_rows = getattr(train_and_evaluate_split, "_raw_rows", [])
    train_and_evaluate_split._raw_rows = []
    prof["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1) if device.type == "cuda" else 0.0
    for k in ("index_build_sec", "train_sec", "val_sec", "ckpt_save_sec", "eval_streaming_sec", "eval_sticky_sec", "eval_windows_sec"):
        prof[k] = round(prof[k], 3)
    summary = {"best_val_acc": round(best_val_acc, 2), "means": means, "confusion_matrix_5s_total": total_cm, "subject_accuracies": subject_results, "raw_window_predictions": raw_rows, "profile_timings": prof}
    return summary, best_weights
