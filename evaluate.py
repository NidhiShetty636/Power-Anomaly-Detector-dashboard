"""Compare both detectors on simulated faults and save results.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from detectors import IsolationForestDetector, ZScoreDetector
from features import WINDOW
from simulator import KINDS, generate


def episodes(alerts, gap=5):
    """Group consecutive alerts into episodes [(first, last), ...]."""
    eps = []
    for i in np.flatnonzero(alerts):
        if eps and i - eps[-1][1] <= gap:
            eps[-1][1] = i
        else:
            eps.append([i, i])
    return eps


def metrics(alerts, events):
    eps = episodes(alerts)
    hit = lambda a, b, s, e: a <= e + WINDOW and b >= s
    detected = [any(hit(a, b, s, e) for a, b in eps) for s, e, _ in events]
    true_eps = sum(any(hit(a, b, s, e) for s, e, _ in events) for a, b in eps)
    recall = sum(detected) / len(events)
    precision = true_eps / len(eps) if eps else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    by_kind = {k: (sum(d for d, ev in zip(detected, events) if ev[2] == k),
                   sum(ev[2] == k for ev in events)) for k in KINDS}
    return dict(precision=precision, recall=recall, f1=f1, episodes=len(eps), by_kind=by_kind)


def main():
    train, _ = generate(seed=1, faults=False)
    test, events = generate(seed=7)

    forest = IsolationForestDetector().fit(train.power.values)
    if_scores = forest.score_series(test.power.values)
    if_alerts = if_scores > 0

    z = ZScoreDetector()
    z_alerts = np.array([z.update(p)[1] for p in test.power.values])

    results = {"Z-score baseline": z_alerts, "Isolation Forest": if_alerts}
    print(f"{len(events)} injected faults in {len(test)} readings\n")
    for name, alerts in results.items():
        m = metrics(alerts, events)
        kinds = ", ".join(f"{k} {d}/{n}" for k, (d, n) in m["by_kind"].items())
        print(f"{name:18s} precision {m['precision']:.2f}  recall {m['recall']:.2f}  "
              f"F1 {m['f1']:.2f}  alert episodes {m['episodes']}  ({kinds})")

    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    for ax, (name, alerts) in zip(axes, [("Power with injected faults", None), *results.items()]):
        ax.plot(test.t, test.power, lw=0.6, color="#1d3f7a")
        for s, e, _ in events:
            ax.axvspan(s, e, color="orange", alpha=0.3)
        if alerts is not None:
            ax.scatter(test.t[alerts], test.power[alerts], s=6, color="red", zorder=3)
        ax.set_title(name, loc="left")
        ax.set_ylabel("Watts")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig("results.png", dpi=120)


if __name__ == "__main__":
    main()
