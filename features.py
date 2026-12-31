"""Turn a window of readings into numbers a model can use."""
import numpy as np

WINDOW = 30


def window_features(w):
    """w has shape (n_windows, WINDOW). Returns shape (n_windows, 6)."""
    diff = np.diff(w, axis=1)
    return np.column_stack([
        w.mean(axis=1),            # average level
        w.std(axis=1),             # variability
        w.max(axis=1),             # peak
        w.min(axis=1),             # lowest value
        np.abs(diff).mean(axis=1), # how jumpy the signal is
        w[:, -1] - w[:, 0],        # trend across the window
    ])
