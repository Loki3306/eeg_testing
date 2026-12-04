"""
Stage B: High-Efficiency Kaggle GPU LOSO Trainer for SixChannelNeuroConformer.

Maximizes Kaggle GPU & CPU utilization:
- torch.backends.cudnn.benchmark = True + TF32 precision enabled.
- FP16 Mixed Precision (torch.amp.autocast + GradScaler).
- Multi-GPU nn.DataParallel automatically enabled when 2x T4 GPUs are present.
- GPU-resident batching (moves per-fold tensors to VRAM once when memory allows) with
  pin_memory=True, num_workers=4, persistent_workers=True DataLoader fallback.
"""

import os
from copy import deepcopy
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from configs.experiment_config import StageBConfig
from src.models.six_channel_conformer import SixChannelNeuroConformer


def _unwrap_model(m):
    return m.module if isinstance(m, torch.nn.DataParallel) else m


def _make_loader(X: np.ndarray, A: np.ndarray, B: np.ndarray, batch_size: int, shuffle: bool, num_workers: int):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(A), torch.from_numpy(B))
    nw = min(num_workers, os.cpu_count() or 2) if torch.cuda.is_available() else 0
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle and (len(X) > batch_size),
        pin_memory=torch.cuda.is_available(),
        num_workers=nw,
        persistent_workers=(nw > 0),
        prefetch_factor=(4 if nw > 0 else None),
    )


def train_loso_fold(
    fold_idx: int,
    test_subj: str,
    train_data: Dict[str, tuple],
    test_data: tuple,
    cfg: StageBConfig,
    save_dir: Path,
) -> Dict:
    torch.manual_seed(cfg.seed + fold_idx)
    np.random.seed(cfg.seed + fold_idx)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    if use_cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_subjs = sorted(train_data.keys())
    val_subj = train_subjs[-1]
    fit_subjs = train_subjs[:-1] if len(train_subjs) > 1 else train_subjs

    X_tr = np.concatenate([train_data[s][0] for s in fit_subjs], axis=0)
    A_tr = np.concatenate([train_data[s][1] for s in fit_subjs], axis=0)
    B_tr = np.concatenate([train_data[s][2] for s in fit_subjs], axis=0)
    X_va, A_va, B_va = train_data[val_subj]
    X_te, A_te, B_te = test_data

    # Check if full fold training tensors fit comfortably inside VRAM (< 40% of free GPU RAM)
    est_bytes = X_tr.nbytes + A_tr.nbytes + B_tr.nbytes + X_va.nbytes + A_va.nbytes + B_va.nbytes
    use_gpu_res = False
    if use_cuda and cfg.gpu_resident:
        free_mem, _ = torch.cuda.mem_get_info(0)
        if est_bytes < free_mem * 0.45:
            use_gpu_res = True

    model = SixChannelNeuroConformer(
        eeg_channels=X_tr.shape[1], audio_bands=A_tr.shape[1],
        d_model=cfg.d_model, conformer_blocks=cfg.conformer_blocks,
        num_heads=cfg.num_heads, ffn_dim=cfg.ffn_dim,
        min_lag=cfg.min_lag_samples, max_lag=cfg.max_lag_samples,
        subsample_stride=cfg.subsample_stride, dropout=cfg.dropout,
    ).to(device)

    if use_cuda and cfg.use_data_parallel and torch.cuda.device_count() > 1 and not use_gpu_res:
        model = torch.nn.DataParallel(model)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and cfg.use_amp))

    if use_gpu_res:
        g_Xtr = torch.from_numpy(X_tr).to(device)
        g_Atr = torch.from_numpy(A_tr).to(device)
        g_Btr = torch.from_numpy(B_tr).to(device)
        g_Xva = torch.from_numpy(X_va).to(device)
        g_Ava = torch.from_numpy(A_va).to(device)
        g_Bva = torch.from_numpy(B_va).to(device)
    else:
        tr_loader = _make_loader(X_tr, A_tr, B_tr, cfg.batch_size, True, cfg.num_workers)
        va_loader = _make_loader(X_va, A_va, B_va, cfg.batch_size * 2, False, cfg.num_workers)

    best_val_acc = 0.0
    best_weights = deepcopy(_unwrap_model(model).state_dict())
    no_imp = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        if use_gpu_res:
            perm = torch.randperm(len(g_Xtr), device=device)
            for s in range(0, len(g_Xtr), cfg.batch_size):
                idx = perm[s:s + cfg.batch_size]
                if len(idx) < 4:
                    continue
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(use_cuda and cfg.use_amp)):
                    delta, _ = model(g_Xtr[idx], g_Atr[idx], g_Btr[idx])
                    loss = F.softplus((0.35 - delta) / 0.5).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
        else:
            for bx, ba, bb in tr_loader:
                bx = bx.to(device, non_blocking=True)
                ba = ba.to(device, non_blocking=True)
                bb = bb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(use_cuda and cfg.use_amp)):
                    delta, _ = model(bx, ba, bb)
                    loss = F.softplus((0.35 - delta) / 0.5).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
        sched.step()

        model.eval()
        va_ok, va_n = 0, 0
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(use_cuda and cfg.use_amp)):
            if use_gpu_res:
                for s in range(0, len(g_Xva), cfg.batch_size * 2):
                    d, _ = model(g_Xva[s:s + cfg.batch_size * 2], g_Ava[s:s + cfg.batch_size * 2], g_Bva[s:s + cfg.batch_size * 2])
                    va_ok += int((d > 0).sum().item())
                    va_n += len(d)
            else:
                for bx, ba, bb in va_loader:
                    d, _ = model(bx.to(device, non_blocking=True), ba.to(device, non_blocking=True), bb.to(device, non_blocking=True))
                    va_ok += int((d > 0).sum().item())
                    va_n += len(d)

        va_acc = va_ok / max(va_n, 1)
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_weights = deepcopy(_unwrap_model(model).state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= cfg.patience:
                break

    if use_gpu_res:
        del g_Xtr, g_Atr, g_Btr, g_Xva, g_Ava, g_Bva
        torch.cuda.empty_cache()

    eval_m = _unwrap_model(model)
    eval_m.load_state_dict(best_weights)
    eval_m.eval()
    te_loader = _make_loader(X_te, A_te, B_te, cfg.batch_size * 2, False, cfg.num_workers)
    te_ok, te_n = 0, 0
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(use_cuda and cfg.use_amp)):
        for bx, ba, bb in te_loader:
            d, _ = eval_m(bx.to(device, non_blocking=True), ba.to(device, non_blocking=True), bb.to(device, non_blocking=True))
            te_ok += int((d > 0).sum().item())
            te_n += len(d)

    ckpt_out = save_dir / f"six_channel_conformer_{test_subj}_seed{cfg.seed}.pt"
    torch.save({"model_state_dict": best_weights, "test_subject": test_subj, "val_acc": best_val_acc}, ckpt_out)
    return {
        "test_subject": test_subj,
        "val_acc": best_val_acc,
        "test_acc": te_ok / max(te_n, 1),
        "gpu_resident": use_gpu_res,
        "checkpoint": str(ckpt_out),
    }
