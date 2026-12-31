"""Simulated power readings (watts, one per second) for a critical device."""
import numpy as np
import pandas as pd

KINDS = ["spike", "drop", "drift"]


def generate(n=6000, seed=0, faults=True):
    """Return (DataFrame[t, power, label, kind], events).
    events is a list of (start, end, kind). label is 1 while a fault is active."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    power = 1000 + 150 * np.sin(2 * np.pi * t / 600) + rng.normal(0, 15, n)
    label = np.zeros(n, dtype=int)
    kind = np.array(["normal"] * n, dtype=object)
    events = []
    if faults:
        for i, start in enumerate(range(300, n - 150, 300)):
            start += int(rng.integers(0, 100))
            k = KINDS[i % 3]
            if k == "spike":      # sudden surge
                length = int(rng.integers(5, 11))
                power[start:start + length] += 600
            elif k == "drop":     # device nearly switches off
                length = int(rng.integers(10, 21))
                power[start:start + length] = 100 + rng.normal(0, 10, length)
            else:                 # slow upward drift, e.g. a failing part
                length = 80
                power[start:start + length] += np.linspace(0, 400, length)
            label[start:start + length] = 1
            kind[start:start + length] = k
            events.append((start, start + length - 1, k))
    return pd.DataFrame({"t": t, "power": power, "label": label, "kind": kind}), events
