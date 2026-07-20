# ⚡ Energy Consumption Anomaly Detector

**Project 1 of 10 — NumPy + Core Python Portfolio Series**
Pure NumPy statistical anomaly detection for facility energy usage. No pandas, no scikit-learn — built to demonstrate raw array-programming fluency: vectorization, broadcasting, and stride-trick windowing.

---

## 🎯 Problem Statement

Facilities managers and energy/utility operators need to catch abnormal consumption spikes (equipment faults, HVAC failures) and drops (sensor dropouts, outages) *fast*, ideally before they show up as a shocking utility bill or an unplanned outage. This tool ingests hourly (or any-interval) energy readings and flags statistically anomalous points automatically.

**Market relevance:** Energy efficiency and smart-metering analytics are a consistent line item in Gulf energy-sector and smart-city (Vision 2030) job postings — this project is built to speak directly to that.

---

## 🧠 Methodology

Two independent, fully vectorized NumPy methods run in parallel, and a reading is only flagged as a **confirmed anomaly** if *both* agree:

| Method | What it catches | Why it's needed |
|---|---|---|
| **Rolling Z-score** | Local deviations from the recent baseline (adapts to daily/seasonal cycles) | Prevents flagging every hot afternoon as an anomaly |
| **IQR (Tukey fence)** | Global extreme values across the whole distribution | Robust to outliers, doesn't assume normality |

Requiring both to agree trades a bit of recall for precision — the right tradeoff for an alerting system, since false alarms erode trust fast.

**Rolling windows are built with `np.lib.stride_tricks.as_strided`** rather than a Python loop — this is the single most interview-relevant piece of code in the project (see Interview Questions below).

---

## 📂 Project Structure

```
01-energy-anomaly-detector/
├── detector.py           # Core detection engine (the reusable library)
├── generate_data.py       # Synthetic data generator (30 days, hourly, realistic cycles)
├── run.py                 # CLI: load CSV -> detect -> report -> chart
├── requirements.txt
├── data/
│   └── facility_energy_kwh.csv
├── outputs/
│   └── anomaly_chart.png
└── tests/
    └── test_detector.py   # 8 unit tests, pytest
```

---

## 🚀 Usage

```bash
pip install -r requirements.txt

# Generate sample data (or point at your own CSV with timestamp,energy_kwh columns)
python generate_data.py

# Run detection
python run.py

# Tune sensitivity
python run.py --window 48 --z-threshold 2.5 --iqr-k 1.5

# Run tests
pytest tests/ -v
```

---

## 📊 Sample Output

```
=======================================================
 ENERGY ANOMALY DETECTION REPORT
=======================================================
  Total Readings              : 720
  Anomalies Detected          : 3
  Anomaly Rate Pct            : 0.42
  Mean Consumption            : 116.83
  Peak Consumption            : 177.22
  ...
  Flagged readings:
    [150] 2026-06-07T06:00:00  ->  177.22 kWh  (z=3.63)
    [380] 2026-06-16T20:00:00  ->  166.79 kWh  (z=3.15)
    [600] 2026-06-26T00:00:00  ->  0.00 kWh  (z=-4.41)
=======================================================
```

![Anomaly Chart](outputs/anomaly_chart.png)

---

## ⚙️ Complexity Notes

- `rolling_window_stats`: **O(n·w)** time (w = window size), **O(n·w)** apparent space — but `as_strided` creates a *view*, not a copy, so real memory overhead is O(1) extra beyond the output arrays.
- `zscore_anomalies` / `iqr_anomalies`: both **O(n)**, fully vectorized — no Python-level loop over the data at any point.
- Alternative for very large streams: an **online/incremental** rolling mean+std (Welford's algorithm) avoids re-scanning windows and enables true streaming detection — noted as a natural v2 upgrade.

---

## ❌ Common Mistakes This Avoids

- Using a **global** mean/std for z-scores (misses local context, floods you with false positives on cyclical data)
- Not guarding against **divide-by-zero** when a window is perfectly flat (e.g., facility shut down)
- Using a Python `for` loop for rolling stats instead of vectorized/strided NumPy (10-100x slower at scale)

---

## 🎓 Interview Questions This Project Prepares You For

1. **"Walk me through how you'd compute a rolling mean in NumPy without pandas."** → stride tricks vs. `np.convolve` vs. cumulative-sum trick — know the tradeoffs of each.
2. **"Why not just use a fixed threshold, like 'anything above 150 kWh is an anomaly'?"** → doesn't adapt to trend/seasonality; a rolling/statistical approach does.
3. **"What's the difference between Z-score and IQR outlier detection, and when would you pick one over the other?"**
4. **"Your data has a sensor that reports 0 during an outage. How does your model behave, and is that correct?"** → this is a real edge case handled in this project (divide-by-zero guard) — good self-directed talking point.
5. **"How would you scale this to a real-time streaming pipeline instead of batch CSVs?"** → Welford's algorithm / online statistics.

---

## 🔭 Next Learning Step

Project 2 in this series (**Retail Sales Demand Forecaster**) reuses the rolling-window pattern built here but shifts from *detection* to *prediction* — a natural next step in the NumPy statistical toolkit.
