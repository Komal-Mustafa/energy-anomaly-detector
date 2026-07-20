"""
generate_data.py
Generates a realistic synthetic facility energy consumption dataset
(hourly readings, 30 days) with injected anomalies, and saves it as CSV.

In a real client engagement you'd point detector.py at their actual
smart-meter export instead of this -- this script exists purely so the
project is runnable end-to-end without needing a real dataset on hand.
"""

import numpy as np
import csv
import os
from datetime import datetime, timedelta

_HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(_HERE, "data", "facility_energy_kwh.csv")
HOURS = 24 * 30  # 30 days of hourly readings


def generate(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    hours = np.arange(HOURS)

    # Daily cycle: low overnight, peak mid-afternoon (typical commercial facility)
    daily_cycle = 15 * np.sin((hours % 24) / 24 * 2 * np.pi - np.pi / 2)
    # Weekly cycle: lower usage on weekends (every 7th day pair)
    day_index = hours // 24
    weekend_dip = np.where((day_index % 7 == 5) | (day_index % 7 == 6), -10, 0)

    baseline = 120 + daily_cycle + weekend_dip
    noise = rng.normal(0, 4, size=HOURS)
    values = baseline + noise

    # Inject realistic anomalies: equipment fault spike, HVAC failure spike,
    # and a sensor dropout (near-zero reading)
    anomaly_points = {
        150: 70,     # sudden equipment spike
        380: 55,     # HVAC malfunction
        600: -100,   # sensor dropout / outage
        610: -95,
    }
    for idx, delta in anomaly_points.items():
        if idx < HOURS:
            values[idx] += delta

    values = np.clip(values, 0, None)  # energy usage can't be negative

    start = datetime(2026, 6, 1)
    timestamps = np.array([(start + timedelta(hours=int(h))).isoformat() for h in hours])

    return timestamps, values


def save_csv(timestamps: np.ndarray, values: np.ndarray, path: str = OUTPUT_PATH) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "energy_kwh"])
        for t, v in zip(timestamps, values):
            writer.writerow([t, round(float(v), 3)])


if __name__ == "__main__":
    ts, vals = generate()
    save_csv(ts, vals)
    print(f"Generated {len(vals)} hourly readings -> {OUTPUT_PATH}")
