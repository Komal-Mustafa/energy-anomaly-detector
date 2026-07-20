"""
test_detector.py
Unit tests for detector.py. Run with: pytest tests/ -v
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detector import rolling_window_stats, zscore_anomalies, iqr_anomalies, detect_anomalies, summarize


def test_rolling_window_stats_shape():
    values = np.arange(100, dtype=np.float64)
    means, stds = rolling_window_stats(values, window=10)
    assert means.shape == values.shape
    assert stds.shape == values.shape


def test_rolling_window_stats_flat_series_has_zero_std():
    values = np.full(50, 42.0)
    _, stds = rolling_window_stats(values, window=5)
    assert np.allclose(stds, 0.0)


def test_rolling_window_stats_rejects_bad_window():
    values = np.arange(10, dtype=np.float64)
    with pytest.raises(ValueError):
        rolling_window_stats(values, window=1)
    with pytest.raises(ValueError):
        rolling_window_stats(values, window=100)


def test_zscore_no_divide_by_zero_on_flat_window():
    values = np.full(20, 10.0)
    means, stds = rolling_window_stats(values, window=5)
    z, flags = zscore_anomalies(values, means, stds)
    assert np.all(np.isfinite(z))
    assert not flags.any()


def test_iqr_flags_obvious_outlier():
    values = np.concatenate([np.random.default_rng(1).normal(50, 2, 100), [500.0]])
    flags = iqr_anomalies(values)
    assert flags[-1] == True
    assert flags[:-1].sum() <= 3  # allow a little noise, but not much


def test_detect_anomalies_catches_injected_spike():
    rng = np.random.default_rng(0)
    ts = np.arange(300)
    values = 100 + rng.normal(0, 2, size=300)
    values[150] += 80  # obvious spike

    result = detect_anomalies(ts, values, window=24)
    assert 150 in result.anomaly_indices


def test_detect_anomalies_no_false_positives_on_clean_data():
    rng = np.random.default_rng(3)
    ts = np.arange(300)
    values = 100 + rng.normal(0, 2, size=300)  # no injected anomalies

    result = detect_anomalies(ts, values, window=24)
    # With clean gaussian noise, expect very few (ideally zero) combined flags
    assert len(result.anomaly_indices) <= 2


def test_summarize_output_keys():
    rng = np.random.default_rng(0)
    ts = np.arange(200)
    values = 100 + rng.normal(0, 2, size=200)
    result = detect_anomalies(ts, values, window=24)
    summary = summarize(result)

    expected_keys = {
        "total_readings", "anomalies_detected", "anomaly_rate_pct",
        "mean_consumption", "peak_consumption", "peak_anomaly_value", "worst_zscore"
    }
    assert expected_keys.issubset(summary.keys())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
