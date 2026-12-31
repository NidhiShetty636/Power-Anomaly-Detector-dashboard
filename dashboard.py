"""Live dashboard:  streamlit run dashboard.py"""
import time

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from detectors import IsolationForestDetector, ZScoreDetector
from simulator import generate

st.set_page_config(page_title="Power anomaly monitor", layout="wide")


@st.cache_resource
def trained_forest():
    train, _ = generate(seed=1, faults=False)
    return IsolationForestDetector().fit(train.power.values)


st.title("Real-time anomalous power detection")
st.caption("A simulated critical device. Readings arrive one at a time and both detectors score each one.")
count = st.sidebar.slider("Readings to replay", 600, 6000, 1800, 300)
per_refresh = st.sidebar.slider("Readings per refresh", 1, 50, 10)

if st.button("Start monitoring"):
    data, _ = generate(seed=7)
    forest, zscore = trained_forest().new_stream(), ZScoreDetector()
    chart, table = st.empty(), st.empty()
    times, powers, z_marks, f_marks, log = [], [], [], [], []

    for i in range(count):
        t, p = int(data.t[i]), float(data.power[i])
        times.append(t)
        powers.append(p)
        _, z_alert = zscore.update(p)
        _, f_alert = forest.update(p)
        if z_alert:
            z_marks.append((t, p))
            log.append({"time (s)": t, "power (W)": round(p, 1), "detector": "Z-score"})
        if f_alert:
            f_marks.append((t, p))
            log.append({"time (s)": t, "power (W)": round(p, 1), "detector": "Isolation Forest"})

        if i % per_refresh == 0 or i == count - 1:
            fig, ax = plt.subplots(figsize=(11, 3.5))
            ax.plot(times[-400:], powers[-400:], lw=1, color="#1d3f7a")
            lo = times[-400:][0]
            for marks, colour, label in ((f_marks, "red", "Isolation Forest"), (z_marks, "orange", "Z-score")):
                shown = [(a, b) for a, b in marks if a >= lo]
                if shown:
                    ax.scatter(*zip(*shown), s=14, color=colour, label=label, zorder=3)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Power (W)")
            if f_marks or z_marks:
                ax.legend(loc="upper left")
            chart.pyplot(fig)
            plt.close(fig)
            if log:
                table.dataframe(pd.DataFrame(log[-10:][::-1]), hide_index=True)
            time.sleep(0.05)
    st.success(f"Finished. {len(log)} alerts raised in {count} readings.")
