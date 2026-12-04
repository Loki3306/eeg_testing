"""Trial-level windowing utilities ensuring strict subject/trial boundaries."""

from typing import List
import numpy as np


def slice_non_overlapping_windows(x: np.ndarray, win_samples: int, axis: int = -1) -> np.ndarray:
    """Slices non-overlapping windows of length win_samples along the time axis."""
    T = x.shape[axis]
    n_win = T // win_samples
    if n_win == 0:
        return np.empty((0,) + x.shape, dtype=x.dtype)
    if axis == 0:
        return np.stack([x[i * win_samples:(i + 1) * win_samples] for i in range(n_win)], axis=0)
    elif axis == -1 or axis == x.ndim - 1:
        slices = [slice(None)] * x.ndim
        out = []
        for i in range(n_win):
            slices[-1] = slice(i * win_samples, (i + 1) * win_samples)
            out.append(x[tuple(slices)])
        return np.stack(out, axis=0)
    raise ValueError(f"Unsupported axis {axis}")


def slice_overlapping_windows(x_ct: np.ndarray, win_samples: int, hop_samples: int) -> List[np.ndarray]:
    """Slices overlapping windows from a single trial (C, T) -> list of (C, win_samples)."""
    T = x_ct.shape[-1]
    windows = []
    start = 0
    while start + win_samples <= T:
        windows.append(x_ct[:, start:start + win_samples])
        start += hop_samples
    return windows
