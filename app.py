"""
app.py
Streamlit web app for the Energy Consumption Anomaly Detector.

This is a thin UI layer only -- all detection logic still lives in
detector.py (pure NumPy). The web app just wires user input -> that
engine -> charts/tables. Keeping this separation means the core project
still honestly demonstrates NumPy skills; Streamlit is presentation only.

Three modes:
  1. Sample data          -- generated on the fly, static
  2. Upload my own CSV    -- one-time upload, static
  3. Live monitor a file  -- re-reads a CSV path on disk every N seconds
                              and redraws automatically. Point this at a
                              file that another process (a real meter feed,
                              a cron job, a script appending rows) is
                              continuously updating.

Run with:
    streamlit run app.py
"""

import io
import os
import csv
from datetime import datetime
import numpy as np
import pandas as pd  # used ONLY for table display, not detection
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from detector import detect_anomalies, summarize
from generate_data import generate as generate_sample_data


st.set_page_config(page_title="Energy Anomaly Detector", page_icon="⚡", layout="wide")

st.title("⚡ Energy Consumption Anomaly Detector")
st.caption("NumPy-powered anomaly detection — rolling Z-score + IQR dual-method flagging")


# --------------------------------------------------------------------------
# Shared loader + renderer (used by all three modes so logic isn't duplicated)
# --------------------------------------------------------------------------

def load_csv_from_path(path: str) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        ts, vals = [], []
        for row in reader:
            ts.append(row["timestamp"])
            vals.append(float(row["energy_kwh"]))
    return np.array(ts), np.array(vals, dtype=np.float64)


def load_csv_from_upload(file) -> tuple[np.ndarray, np.ndarray]:
    content = file.getvalue().decode("utf-8")
    reader = csv.DictReader(io.StringIO(content))
    ts, vals = [], []
    for row in reader:
        ts.append(row["timestamp"])
        vals.append(float(row["energy_kwh"]))
    return np.array(ts), np.array(vals, dtype=np.float64)


def render_dashboard(timestamps: np.ndarray, values: np.ndarray,
                      window: int, z_threshold: float, iqr_k: float,
                      key_prefix: str = "static") -> None:
    """Runs detection on the given series and renders metrics + chart + table.
    key_prefix keeps Streamlit widget keys unique between static and live modes
    so they don't collide when both could theoretically render in one session."""

    if window >= len(values):
        st.error(f"Window size ({window}) must be smaller than the dataset length ({len(values)}).")
        return

    result = detect_anomalies(timestamps, values, window=window,
                               z_threshold=z_threshold, iqr_k=iqr_k)
    summary = summarize(result)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Readings", summary["total_readings"])
    col2.metric("Anomalies Detected", summary["anomalies_detected"])
    col3.metric("Anomaly Rate", f"{summary['anomaly_rate_pct']}%")
    col4.metric("Worst Z-score", summary["worst_zscore"])

    st.subheader("Consumption Over Time")
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(result.values))
    ax.plot(x, result.values, color="#2E86AB", linewidth=1, label="Energy Usage (kWh)")
    ax.plot(x, result.rolling_mean, color="#A23B72", linewidth=1,
            linestyle="--", alpha=0.7, label="Rolling Mean")
    ax.fill_between(x, result.rolling_mean - 3 * result.rolling_std,
                     result.rolling_mean + 3 * result.rolling_std,
                     color="#A23B72", alpha=0.08, label="Normal Range (±3σ)")
    if len(result.anomaly_indices) > 0:
        ax.scatter(result.anomaly_indices, result.values[result.anomaly_indices],
                    color="#F18F01", s=80, zorder=5, edgecolor="black", label="Anomaly")
    ax.set_xlabel("Reading Index")
    ax.set_ylabel("Energy (kWh)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)  # prevent memory buildup across repeated auto-refreshes

    st.subheader("Flagged Anomalies")
    if len(result.anomaly_indices) > 0:
        table_data = {
            "Index": result.anomaly_indices,
            "Timestamp": result.timestamps[result.anomaly_indices],
            "Value (kWh)": np.round(result.values[result.anomaly_indices], 2),
            "Z-score": np.round(result.z_scores[result.anomaly_indices], 2),
        }
        st.dataframe(pd.DataFrame(table_data), width="stretch", hide_index=True)
    else:
        st.success("No anomalies detected at the current thresholds.")

    report_csv = io.StringIO()
    writer = csv.writer(report_csv)
    writer.writerow(["index", "timestamp", "value_kwh", "z_score", "is_anomaly"])
    for i in range(len(result.values)):
        writer.writerow([i, result.timestamps[i], round(float(result.values[i]), 3),
                          round(float(result.z_scores[i]), 3), bool(result.is_anomaly_combined[i])])
    st.download_button("⬇ Download Full Report (CSV)", report_csv.getvalue(),
                        file_name="anomaly_report.csv", mime="text/csv",
                        key=f"{key_prefix}_download")


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("1. Data Source")
    source = st.radio(
        "Choose input",
        ["Use sample data", "Upload my own CSV", "Live monitor a CSV file"],
    )

    uploaded_file = None
    live_path = None
    refresh_seconds = 5

    if source == "Upload my own CSV":
        uploaded_file = st.file_uploader("CSV with columns: timestamp, energy_kwh", type=["csv"])

    elif source == "Live monitor a CSV file":
        live_path = st.text_input(
            "Path to CSV file on disk",
            value="data/facility_energy_kwh.csv",
            help="Point this at a file that gets updated/appended to by another "
                 "process (a real meter export, a script, a cron job). The app "
                 "re-reads it on the interval below and redraws automatically.",
        )
        refresh_seconds = st.slider("Auto-refresh interval (seconds)", min_value=2, max_value=60, value=5)

    st.header("2. Detection Settings")
    window = st.slider("Rolling window size", min_value=4, max_value=168, value=24, step=2,
                        help="Number of points used to compute the local baseline (24 = 1 day for hourly data)")
    z_threshold = st.slider("Z-score threshold", min_value=1.5, max_value=5.0, value=3.0, step=0.1,
                             help="Higher = fewer, more extreme anomalies flagged")
    iqr_k = st.slider("IQR fence multiplier (k)", min_value=1.0, max_value=3.0, value=1.5, step=0.1,
                       help="1.5 = standard boxplot fence, 3.0 = extreme-outlier-only fence")


# --------------------------------------------------------------------------
# Main area — dispatch by mode
# --------------------------------------------------------------------------

if source == "Use sample data":
    timestamps, values = generate_sample_data()
    st.info("Using generated 30-day synthetic sample dataset with 4 injected anomalies.")
    render_dashboard(timestamps, values, window, z_threshold, iqr_k, key_prefix="sample")

elif source == "Upload my own CSV":
    if uploaded_file is not None:
        try:
            timestamps, values = load_csv_from_upload(uploaded_file)
            render_dashboard(timestamps, values, window, z_threshold, iqr_k, key_prefix="upload")
        except Exception as e:
            st.error(f"Could not parse CSV. Expected columns: timestamp, energy_kwh. Error: {e}")
    else:
        st.info("Upload a CSV in the sidebar to get started.")

elif source == "Live monitor a CSV file":
    st.info(f"🔴 Live — re-reading `{live_path}` every {refresh_seconds}s. "
            f"Update that file from another process and this dashboard will pick it up.")

    @st.fragment(run_every=refresh_seconds)
    def live_section():
        if not live_path or not os.path.exists(live_path):
            st.warning(f"Waiting for file: `{live_path}` (not found yet).")
            return
        try:
            timestamps, values = load_csv_from_path(live_path)
        except Exception as e:
            st.error(f"Could not read/parse the file. Error: {e}")
            return

        st.caption(f"Last refreshed: {datetime.now().strftime('%H:%M:%S')}  |  {len(values)} readings loaded")
        render_dashboard(timestamps, values, window, z_threshold, iqr_k, key_prefix="live")

    live_section()
