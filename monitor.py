"""Real-time monitor: reads one value at a time, prints alerts, logs them to alerts.csv.

    python monitor.py            # about 20 readings per second
    python monitor.py --speed 0  # as fast as possible
"""
import argparse
import csv
import time

from detectors import IsolationForestDetector, ZScoreDetector
from simulator import generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", type=float, default=20, help="readings per second, 0 = no delay")
    parser.add_argument("--readings", type=int, default=3000)
    args = parser.parse_args()

    train, _ = generate(seed=1, faults=False)
    forest = IsolationForestDetector().fit(train.power.values)
    zscore = ZScoreDetector()
    live, _ = generate(seed=7)

    with open("alerts.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["time_s", "power_w", "detector", "score"])
        for t, power in zip(live.t[:args.readings], live.power[:args.readings]):
            for name, det in (("zscore", zscore), ("isolation_forest", forest)):
                score, alert = det.update(power)
                if alert:
                    print(f"[{t:5d}s] ALERT {name:16s} power={power:7.1f} W  score={score:.2f}")
                    out.writerow([t, round(power, 1), name, round(score, 3)])
            if args.speed:
                time.sleep(1 / args.speed)


if __name__ == "__main__":
    main()
