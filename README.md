# Real-time anomalous power consumption detection

A tool that watches the power draw of a critical device (readings in watts, one per second)
and raises an alert when the pattern looks abnormal. Built as a software-only prototype:
the readings are simulated, but the detectors take one reading at a time, so a real sensor
(for example an ESP32 with a current sensor over MQTT) could feed them instead.

## Run

    pip install -r requirements.txt
    python evaluate.py          # compare detectors, saves results.png
    python monitor.py           # live console monitor, writes alerts.csv
    streamlit run dashboard.py  # live dashboard in the browser

## How it works

| File | Job |
|---|---|
| `simulator.py` | Normal load (daily-style cycle plus noise) with injected spikes, drops and slow drifts |
| `features.py` | Turns the last 30 readings into 6 numbers (mean, std, max, min, jumpiness, trend) |
| `detectors.py` | Z-score baseline and an Isolation Forest trained on normal data only |
| `evaluate.py` | Precision, recall and F1 per fault, plus a plot |
| `monitor.py` | Streams readings, prints alerts, logs them to CSV |
| `dashboard.py` | Streamlit live chart and alert table |

## Results (19 injected faults in 6000 readings)

| Detector | Precision | Recall | F1 | Spikes | Drops | Drifts |
|---|---|---|---|---|---|---|
| Z-score baseline | 0.88 | 0.74 | 0.80 | 7/7 | 6/6 | 1/6 |
| Isolation Forest | 0.78 | 1.00 | 0.88 | 7/7 | 6/6 | 6/6 |

Metrics are per fault, not per reading: a fault counts as detected if an alert appears during it
(or within one window afterwards), and an alert episode is a false alarm if it overlaps no fault.

The baseline catches sudden changes but misses slow drifts because its recent average drifts too.
The Isolation Forest also looks at the trend inside each window, so it catches them, at the cost of
a few more false alarms.

![results](results.png)

## Limits and ideas

- The data is simulated. Next step: test on a real dataset such as UK-DALE or REDD.
- Thresholds are fixed. Tune them for a real device.
- Try an LSTM autoencoder and compare.
