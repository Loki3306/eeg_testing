"""Stage B: Subject-Independent LOSO Trainer for SixChannelNeuroConformer (for Kaggle GPU)."""

from copy import deepcopy
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from configs.experiment_config import StageBConfig
from src.models.six_channel_conformer import SixChannelNeuroConformer


def train_loso_fold(
    fold_idx: int,
    test_subj: str,
    train_data: Dict[str, tuple],
    test_data: tuple,
    cfg: StageBConfig,
    save_dir: Path,
) -> Dict:
    """
    Trains SixChannelNeuroConformer on train_data (excluding test_subj cleanly), selects best
    checkpoint strictly on an internal validation subject, and evaluates on held-out test_subj.
    """
    torch.manual_seed(cfg.seed + fold_idx)
    np.random.seed(cfg.seed + fold_idx)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_subjs = sorted(train_data.keys())
    val_subj = train_subjs[-1]
    fit_subjs = train_subjs[:-1] if len(train_subjs) > 1 else train_subjs

    X_tr = np.concatenate([train_data[s][0] for s in fit_subjs], axis=0)
    A_tr = np.concatenate([train_data[s][1] for s in fit_subjs], axis=0)
    B_tr = np.concatenate([train_data[s][2] for s in fit_subjs], axis=0)
    X_va, A_va, B_va = train_data[val_subj]

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(A_tr), torch.from_numpy(B_tr)), batch_size=cfg.batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(A_va), torch.from_numpy(B_va)), batch_size=cfg.batch_size, shuffle=False)

    model = SixChannelNeuroConformer(
        eeg_channels=X_tr.shape[1], audio_bands=A_tr.shape[1],
        d_model=cfg.d_model, conformer_blocks=cfg.conformer_blocks,
        num_heads=cfg.num_heads, ffn_dim=cfg.ffn_dim,
        min_lag=cfg.min_lag_samples, max_lag=cfg.max_lag_samples,
        subsample_stride=cfg.subsample_stride, dropout=cfg.dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=1e-5)

    best_val_acc, best_weights, no_imp = 0.0, deepcopy(model.state_dict()), 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for bx, ba, bb in tr_loader:
            bx, ba, bb = bx.to(device), ba.to(device), bb.to(device)
            opt.zero_grad()
            delta, _ = model(bx, ba, bb)
            loss = F.softplus((0.35 - delta) / 0.5).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        va_ok, va_n = 0, 0
        with torch.no_grad():
            for bx, ba, bb in va_loader:
                d, _ = model(bx.to(device), ba.to(device), bb.to(device))
                va_ok += int((d > 0).sum().item())
                va_n += len(d)
        va_acc = va_ok / max(va_n, 1)
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_weights = deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= cfg.patience:
                break

    model.load_state_dict(best_weights)
    model.eval()
    X_te, A_te, B_te = test_data
    te_loader = DataLoader(TensorDataset(torch.from_numpy(X_te), torch.from_numpy(A_te), torch.from_numpy(B_te)), batch_size=cfg.batch_size, shuffle=False)
    te_ok, te_n = 0, 0
    with torch.no_grad():
        for bx, ba, bb in te_loader:
            d, _ = model(bx.to(device), ba.to(device), bb.to(device))
            te_ok += int((d > 0).sum().item())
            te_n += len(d)

    ckpt_out = save_dir / f"six_channel_conformer_{test_subj}_seed{cfg.seed}.pt"
    torch.save({"model_state_dict": best_weights, "test_subject": test_subj, "val_acc": best_val_acc}, ckpt_out)
    return {"test_subject": test_subj, "val_acc": best_val_acc, "test_acc": te_ok / max(te_n, 1), "checkpoint": str(ckpt_out)}
