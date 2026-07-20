"""
detector.py
Energy Consumption Anomaly Detector
-------------------------------------------------
Flags unusual spikes/drops in facility energy usage using pure NumPy
statistical methods: Z-score, rolling (moving) statistics, and IQR.

No pandas is used deliberately -- this project exists to demonstrate
raw NumPy fluency (vectorized ops, broadcasting, stride tricks) which
is what Gulf/UAE energy-analytics and industrial IoT job postings
specifically screen for.

Author: Komal
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------

@dataclass
class AnomalyResult:
    """Container for anomaly detection output. Keeping this as a dataclass
    (instead of returning a raw tuple) makes downstream code self-documenting
    and easy to extend without breaking callers -- a small but real
    production-quality habit."""
    timestamps: np.ndarray          # shape (n,)
    values: np.ndarray              # shape (n,)
    z_scores: np.ndarray            # shape (n,)
    rolling_mean: np.ndarray        # shape (n,)
    rolling_std: np.ndarray         # shape (n,)
    is_anomaly_zscore: np.ndarray   # boolean mask, shape (n,)
    is_anomaly_iqr: np.ndarray      # boolean mask, shape (n,)
    is_anomaly_combined: np.ndarray # boolean mask, shape (n,) -- flagged by BOTH methods
    anomaly_indices: np.ndarray     # indices where is_anomaly_combined is True


# --------------------------------------------------------------------------
# Core statistical functions
# --------------------------------------------------------------------------

def rolling_window_stats(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute a centered rolling mean and rolling std using NumPy stride
    tricks -- O(n) memory-efficient windowing without a Python for-loop.

    Time complexity:  O(n * window)   (the aggregation itself)
    Space complexity: O(n * window)   for the view (no data copy is made
                       by as_strided, so this is much cheaper than it looks)

    Edge handling: the first (window-1) points don't have a full window
    behind them. We pad by mirroring the first value's stats backward,
    which is a defensible choice for stable consumption baselines. An
    alternative would be np.nan for the warm-up period -- simpler, but
    it forces every downstream consumer to explicitly handle NaNs.
    """
    n = len(values)
    if window < 2:
        raise ValueError("window must be >= 2")
    if window > n:
        raise ValueError("window cannot exceed the length of the series")

    # Build a 2D view: each row is one window of `window` consecutive points.
    # This uses stride tricks -- no data is copied, just re-viewed.
    shape = (n - window + 1, window)
    strides = (values.strides[0], values.strides[0])
    windows = np.lib.stride_tricks.as_strided(values, shape=shape, strides=strides)

    means = windows.mean(axis=1)
    stds = windows.std(axis=1)

    # Pad the front so the output aligns 1:1 with the input series length.
    pad = window - 1
    means_full = np.concatenate([np.full(pad, means[0]), means])
    stds_full = np.concatenate([np.full(pad, stds[0]), stds])

    return means_full, stds_full


def zscore_anomalies(values: np.ndarray, rolling_mean: np.ndarray,
                      rolling_std: np.ndarray, threshold: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Flags a point as anomalous if it deviates from its local rolling mean
    by more than `threshold` standard deviations.

    Why rolling (not global) mean/std: energy usage has daily/seasonal
    trend -- a global z-score would flag every summer afternoon as an
    "anomaly" just because it's hotter than the yearly average. Rolling
    stats adapt to the local baseline.

    threshold=3.0 is the standard "3-sigma rule" (~99.7% of normal data
    falls within 3 std devs under a normal distribution). Tighten to 2.5
    for higher sensitivity (more false positives), loosen to 3.5+ for
    industrial settings with naturally noisy sensors.
    """
    # Avoid divide-by-zero on perfectly flat windows (e.g. facility offline)
    safe_std = np.where(rolling_std == 0, 1e-9, rolling_std)
    z = (values - rolling_mean) / safe_std
    is_anomaly = np.abs(z) > threshold
    return z, is_anomaly


def iqr_anomalies(values: np.ndarray, k: float = 1.5) -> np.ndarray:
    """
    Classic Tukey IQR fence method, fully vectorized.

    Q1, Q3 = 25th / 75th percentile
    IQR = Q3 - Q1
    Anomaly if value < Q1 - k*IQR  OR  value > Q3 + k*IQR

    k=1.5 = standard "mild outlier" fence (matches boxplot whiskers).
    k=3.0 = "extreme outlier" fence, use for high-stakes alerting where
    you want to suppress noise.

    Unlike the rolling z-score, this uses the GLOBAL distribution --
    it complements the local method by catching values that are extreme
    relative to the whole dataset, not just their neighborhood.
    """
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    lower_fence = q1 - k * iqr
    upper_fence = q3 + k * iqr
    return (values < lower_fence) | (values > upper_fence)


def detect_anomalies(timestamps: np.ndarray, values: np.ndarray,
                      window: int = 24, z_threshold: float = 3.0,
                      iqr_k: float = 1.5) -> AnomalyResult:
    """
    Main entry point: runs both detection methods and combines them.

    Using BOTH z-score (local/adaptive) and IQR (global/robust) and
    requiring agreement from both before calling something a "confirmed"
    anomaly is a real production pattern -- it trades recall for precision,
    which is usually what you want for an alerting system nobody wants
    to get paged by falsely.
    """
    values = np.asarray(values, dtype=np.float64)
    timestamps = np.asarray(timestamps)

    rolling_mean, rolling_std = rolling_window_stats(values, window)
    z_scores, z_anomalies = zscore_anomalies(values, rolling_mean, rolling_std, z_threshold)
    iqr_flags = iqr_anomalies(values, iqr_k)

    combined = z_anomalies & iqr_flags
    anomaly_idx = np.where(combined)[0]

    return AnomalyResult(
        timestamps=timestamps,
        values=values,
        z_scores=z_scores,
        rolling_mean=rolling_mean,
        rolling_std=rolling_std,
        is_anomaly_zscore=z_anomalies,
        is_anomaly_iqr=iqr_flags,
        is_anomaly_combined=combined,
        anomaly_indices=anomaly_idx,
    )


# --------------------------------------------------------------------------
# Summary / reporting helpers
# --------------------------------------------------------------------------

def summarize(result: AnomalyResult) -> dict:
    """Business-facing summary stats -- the kind of output a facility
    manager (not a data scientist) would actually want to see."""
    n = len(result.values)
    n_anom = len(result.anomaly_indices)
    return {
        "total_readings": n,
        "anomalies_detected": n_anom,
        "anomaly_rate_pct": round(100 * n_anom / n, 2),
        "mean_consumption": round(float(result.values.mean()), 2),
        "peak_consumption": round(float(result.values.max()), 2),
        "peak_anomaly_value": (
            round(float(result.values[result.anomaly_indices].max()), 2)
            if n_anom > 0 else None
        ),
        "worst_zscore": round(float(np.abs(result.z_scores).max()), 2),
    }


if __name__ == "__main__":
    # Minimal smoke test when run directly
    rng = np.random.default_rng(42)
    ts = np.arange(200)
    baseline = 100 + 10 * np.sin(ts / 12)  # daily-ish cycle
    noise = rng.normal(0, 3, size=200)
    vals = baseline + noise
    vals[[50, 120, 150]] += [60, -55, 45]  # inject spikes/drops

    res = detect_anomalies(ts, vals, window=24)
    print(summarize(res))
    print("Anomaly indices:", res.anomaly_indices)
