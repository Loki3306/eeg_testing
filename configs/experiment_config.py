"""Experiment hyperparameters for Stage A (Smoke Test / Ridge) and Stage B (6-Ch NeuroConformer)."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class StageAConfig:
    seed: int = 44
    window_sec: float = 5.0
    eval_windows_sec: List[float] = field(default_factory=lambda: [2.0, 5.0, 10.0, 20.0])
    ridge_alphas: List[float] = field(default_factory=lambda: [1e2, 1e3, 1e4, 1e5, 1e6])
    lag_min_ms: float = 0.0
    lag_max_ms: float = 250.0
    use_car: bool = True
    use_eog_regression: bool = True
    causal_filtering: bool = True
    n_jobs: int = -1  # Use all Kaggle CPU cores


@dataclass
class StageBConfig:
    seed: int = 44
    eeg_channels: int = 12  # 6 ERP + 6 Alpha (dual-band)
    audio_channels: int = 17  # 1 broadband + 8 Gammatone + 8 acoustic onsets
    d_model: int = 64
    conformer_blocks: int = 2
    num_heads: int = 4
    ffn_dim: int = 128
    min_lag_samples: int = -2
    max_lag_samples: int = 18
    subsample_stride: int = 2
    window_sec: float = 5.0
    train_hop_sec: float = 1.0
    eval_hop_sec: float = 0.5
    batch_size: int = 256       # Saturated for Kaggle 15GB VRAM / 2x T4 Tensor Cores
    epochs: int = 12
    patience: int = 5
    lr: float = 1.8e-4          # Scaled smoothly with batch_size=256
    weight_decay: float = 5e-2
    dropout: float = 0.25
    head_dropout: float = 0.35
    num_workers: int = 4
    use_amp: bool = True
    use_data_parallel: bool = True
    gpu_resident: bool = True   # Keep per-fold tensors directly in VRAM when sufficient memory exists
