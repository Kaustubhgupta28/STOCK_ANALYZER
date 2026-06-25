"""
Tests for the pure compute functions in data_layer.py.
Uses synthetic OHLCV data, so these run with zero internet access.
"""

import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data_layer import compute_technical_indicators, compute_fundamental_summary


def make_synthetic_ohlcv(days: int = 250, start_price: float = 100.0, trend: float = 0.0, seed: int = 42) -> pd.DataFrame:
    """Random-walk OHLCV generator. `trend` is a daily drift added to returns."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(loc=trend, scale=0.015, size=days)
    close = start_price * np.cumprod(1 + returns)
    high = close * (1 + np.abs(rng.normal(0, 0.005, days)))
    low = close * (1 - np.abs(rng.normal(0, 0.005, days)))
    open_ = close * (1 + rng.normal(0, 0.003, days))
    volume = rng.integers(1_000_000, 5_000_000, days).astype(float)

    start = pd.Timestamp.today().normalize() - pd.tseries.offsets.BDay(days - 1)
    dates = pd.date_range(start=start, periods=days, freq="B")
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


def test_uptrend_detected():
    df = make_synthetic_ohlcv(days=260, trend=0.004)  # strong positive drift
    result = compute_technical_indicators(df)
    assert result["trend"] == "Uptrend", f"Expected Uptrend, got {result['trend']}"
    assert result["last_price"] > 0
    print("PASS: uptrend detection ->", result["trend"])


def test_downtrend_detected():
    df = make_synthetic_ohlcv(days=260, trend=-0.004)  # strong negative drift
    result = compute_technical_indicators(df)
    assert result["trend"] == "Downtrend", f"Expected Downtrend, got {result['trend']}"
    print("PASS: downtrend detection ->", result["trend"])


def test_rsi_bounds():
    df = make_synthetic_ohlcv(days=100, trend=0.0)
    result = compute_technical_indicators(df)
    assert result["rsi_14"] is not None
    assert 0 <= result["rsi_14"] <= 100, "RSI must be between 0 and 100"
    print("PASS: RSI in bounds ->", result["rsi_14"])


def test_short_history_graceful():
    # Only 10 days — not enough for SMA200/50, should not crash
    df = make_synthetic_ohlcv(days=10)
    result = compute_technical_indicators(df)
    assert result["sma_200"] is None
    assert "Insufficient data" in result["trend"]
    print("PASS: short-history handled gracefully ->", result["trend"])

def test_output_keys_present():
    df = make_synthetic_ohlcv(days=260)
    result = compute_technical_indicators(df)
    expected_keys = {
        "last_price", "change_pct_1d", "rsi_14", "rsi_signal",
        "macd_histogram", "macd_signal", "sma_20", "sma_50", "sma_200",
        "trend", "bollinger_upper", "bollinger_lower", "bollinger_position",
        "volume_signal", "as_of",
    }
    assert expected_keys.issubset(result.keys())
    print("PASS: all expected technical keys present")


def test_fundamental_summary_handles_missing_fields():
    fake_info = {"longName": "Test Corp", "trailingPE": 22.5, "sector": "Technology"}
    result = compute_fundamental_summary(fake_info)
    assert result["company_name"] == "Test Corp"
    assert result["pe_trailing"] == 22.5
    assert result["debt_to_equity"] is None  # field absent from fake_info -> safely None
    print("PASS: fundamental summary handles missing fields ->", result)


if __name__ == "__main__":
    test_uptrend_detected()
    test_downtrend_detected()
    test_rsi_bounds()
    test_short_history_graceful()
    test_output_keys_present()
    test_fundamental_summary_handles_missing_fields()
    print("\nAll Phase 1 compute-layer tests passed.")
