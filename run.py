"""
run.py
End-to-end CLI: load a facility energy CSV -> detect anomalies -> print a
business-facing report -> save an annotated chart.

Usage:
    python run.py                                  # uses default sample data
    python run.py --input data/my_export.csv        # your own data
    python run.py --window 48 --z-threshold 2.5     # tune sensitivity
"""

import argparse
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt

from detector import detect_anomalies, summarize

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_csv(path: str) -> tuple[np.ndarray, np.ndarray]:
    timestamps, values = [], []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            timestamps.append(row["timestamp"])
            values.append(float(row["energy_kwh"]))
    return np.array(timestamps), np.array(values, dtype=np.float64)


def print_report(summary: dict, result) -> None:
    print("\n" + "=" * 55)
    print(" ENERGY ANOMALY DETECTION REPORT")
    print("=" * 55)
    for k, v in summary.items():
        label = k.replace("_", " ").title()
        print(f"  {label:<28}: {v}")
    print("-" * 55)
    if len(result.anomaly_indices) > 0:
        print("  Flagged readings:")
        for idx in result.anomaly_indices:
            print(f"    [{idx}] {result.timestamps[idx]}  ->  "
                  f"{result.values[idx]:.2f} kWh  (z={result.z_scores[idx]:.2f})")
    else:
        print("  No anomalies detected at current thresholds.")
    print("=" * 55 + "\n")


def plot_result(result, output_path: str) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(result.values))

    ax.plot(x, result.values, color="#2E86AB", linewidth=1, label="Energy Usage (kWh)")
    ax.plot(x, result.rolling_mean, color="#A23B72", linewidth=1,
            linestyle="--", label="Rolling Mean", alpha=0.7)
    ax.fill_between(
        x,
        result.rolling_mean - 3 * result.rolling_std,
        result.rolling_mean + 3 * result.rolling_std,
        color="#A23B72", alpha=0.08, label="Normal Range (±3σ)"
    )

    if len(result.anomaly_indices) > 0:
        ax.scatter(result.anomaly_indices, result.values[result.anomaly_indices],
                    color="#F18F01", s=90, zorder=5, edgecolor="black",
                    label="Anomaly", marker="o")

    ax.set_title("Facility Energy Consumption — Anomaly Detection", fontsize=14, fontweight="bold")
    ax.set_xlabel("Hour Index")
    ax.set_ylabel("Energy (kWh)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f"Chart saved -> {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Energy Consumption Anomaly Detector")
    parser.add_argument("--input", default=os.path.join(_HERE, "data", "facility_energy_kwh.csv"))
    parser.add_argument("--window", type=int, default=24, help="Rolling window size (default 24 = 1 day of hourly data)")
    parser.add_argument("--z-threshold", type=float, default=3.0)
    parser.add_argument("--iqr-k", type=float, default=1.5)
    parser.add_argument("--output", default=os.path.join(_HERE, "outputs", "anomaly_chart.png"))
    args = parser.parse_args()

    timestamps, values = load_csv(args.input)
    result = detect_anomalies(timestamps, values, window=args.window,
                               z_threshold=args.z_threshold, iqr_k=args.iqr_k)
    summary = summarize(result)

    print_report(summary, result)
    plot_result(result, args.output)


if __name__ == "__main__":
    main()
