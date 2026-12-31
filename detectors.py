"""Two detectors with the same interface: update(reading) -> (score, alert)."""
import copy
from collections import deque

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import IsolationForest

from features import WINDOW, window_features


class ZScoreDetector:
    """Baseline: alert when a reading is far from the recent average."""

    def __init__(self, history=100, threshold=3.5, min_history=30):
        self.history = deque(maxlen=history)
        self.threshold = threshold
        self.min_history = min_history

    def update(self, x):
        score, alert = 0.0, False
        if len(self.history) >= self.min_history:
            mean, std = np.mean(self.history), np.std(self.history) + 1e-9
            score = abs(x - mean) / std
            alert = score > self.threshold
        self.history.append(x)
        return score, bool(alert)


class IsolationForestDetector:
    """Learns what normal windows look like, then flags windows that differ."""

    def __init__(self, contamination=0.005, seed=0):
        self.model = IsolationForest(n_estimators=200, contamination=contamination,
                                     random_state=seed)
        self.buffer = deque(maxlen=WINDOW)

    def fit(self, series):
        windows = sliding_window_view(np.asarray(series), WINDOW)
        self.model.fit(window_features(windows))
        return self

    def new_stream(self):
        """Same trained model, empty buffer (one per live session)."""
        other = copy.copy(self)
        other.buffer = deque(maxlen=WINDOW)
        return other

    def update(self, x):
        self.buffer.append(x)
        if len(self.buffer) < WINDOW:
            return 0.0, False
        feats = window_features(np.array(self.buffer)[None, :])
        score = -float(self.model.decision_function(feats)[0])  # higher = stranger
        return score, score > 0

    def score_series(self, series):
        """Fast offline version of update() for a whole series."""
        windows = sliding_window_view(np.asarray(series), WINDOW)
        scores = -self.model.decision_function(window_features(windows))
        return np.concatenate([np.zeros(WINDOW - 1), scores])
