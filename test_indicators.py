import numpy as np
import pandas as pd
import pytest

from fonzi2.technical.indicators import rsi, validate_ohlcv, atr


def test_rsi_warmup_remains_nan():
    close = pd.Series(np.arange(100.0, 130.0))
    result = rsi(close, 14)
    assert result.iloc[:14].isna().all()
    assert result.iloc[-1] == pytest.approx(100.0)


def test_rsi_flat_market_is_50_after_warmup():
    result = rsi(pd.Series([100.0] * 30), 14)
    assert result.iloc[14:].dropna().iloc[-1] == pytest.approx(50.0)


def test_rsi_all_losses_is_zero():
    result = rsi(pd.Series(np.arange(130.0, 100.0, -1)), 14)
    assert result.dropna().iloc[-1] == pytest.approx(0.0)


def sample_bars(n=40):
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    close = np.linspace(100, 120, n)
    return pd.DataFrame({
        "Open": close - 0.2, "High": close + 1,
        "Low": close - 1, "Close": close, "Volume": 1000
    }, index=idx)


def test_ohlcv_validation_and_atr():
    bars = sample_bars()
    assert atr(bars, 14).notna().sum() > 0
    bad = bars.copy()
    bad.iloc[0, bad.columns.get_loc("High")] = 1
    with pytest.raises(ValueError):
        validate_ohlcv(bad)


def test_duplicate_index_rejected():
    bars = sample_bars()
    bars.index = [bars.index[0]] * len(bars)
    with pytest.raises(ValueError):
        validate_ohlcv(bars)
