"""
simulate_live_feed.py
Appends a new energy reading to the CSV file every few seconds, to simulate
a real live meter feed for testing app.py's "Live monitor a CSV file" mode.

Run this in a SEPARATE terminal while the Streamlit app is running:

    python simulate_live_feed.py

Leave both running side by side:
  Terminal 1: streamlit run app.py   (select "Live monitor a CSV file")
  Terminal 2: python simulate_live_feed.py

Every few seconds this script appends one new row to data/facility_energy_kwh.csv.
Occasionally (5% chance) it injects a spike so you can watch the dashboard
actually flag something live.
"""

import csv
import os
import time
import numpy as np
from datetime import datetime, timedelta

_HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(_HERE, "data", "facility_energy_kwh.csv")
INTERVAL_SECONDS = 5  # how often to append a new reading


def ensure_file_exists():
    if not os.path.exists(CSV_PATH):
        os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "energy_kwh"])


def get_last_timestamp() -> datetime:
    with open(CSV_PATH, "r") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return datetime.now()
    return datetime.fromisoformat(rows[-1]["timestamp"])


def append_reading(rng: np.random.Generator, last_ts: datetime) -> float:
    new_ts = last_ts + timedelta(hours=1)  # simulate hourly readings arriving
    baseline = 120 + 15 * np.sin((new_ts.hour / 24) * 2 * np.pi - np.pi / 2)
    noise = rng.normal(0, 4)
    value = baseline + noise

    if rng.random() < 0.05:  # 5% chance of an injected anomaly, for demo purposes
        value += rng.choice([-1, 1]) * rng.uniform(50, 90)
    value = max(0, value)

    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([new_ts.isoformat(), round(float(value), 3)])

    return value


if __name__ == "__main__":
    ensure_file_exists()
    rng = np.random.default_rng()
    print(f"Simulating a live feed -> {CSV_PATH}")
    print(f"Appending a new reading every {INTERVAL_SECONDS}s. Press Ctrl+C to stop.\n")

    try:
        while True:
            last_ts = get_last_timestamp()
            value = append_reading(rng, last_ts)
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Appended reading: {value:.2f} kWh")
            time.sleep(INTERVAL_SECONDS)
    except KeyboardInterrupt:
        print("\nStopped.")
