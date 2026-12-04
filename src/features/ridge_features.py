"""Future-lagged EEG design matrix builder for backward Stimulus Reconstruction (Ridge AAD)."""

import numpy as np


def build_future_lagged_eeg(eeg_2d: np.ndarray, max_lag_samples: int = 16) -> np.ndarray:
    """
    Constructs backward TRF feature matrix predicting audio(t) from future EEG(t + tau),
    tau in [0, max_lag_samples] (0..250 ms at 64 Hz).
    eeg_2d: (T, C) -> returns (T, C * (max_lag_samples + 1)).
    """
    T, C = eeg_2d.shape
    cols = []
    for lag in range(max_lag_samples + 1):
        if lag == 0:
            shifted = eeg_2d
        else:
            shifted = np.zeros_like(eeg_2d)
            shifted[:-lag] = eeg_2d[lag:]
        cols.append(shifted)
    return np.concatenate(cols, axis=1).astype(np.float64)
