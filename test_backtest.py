import pandas as pd
import pytest
from fonzi2.backtesting.engine import run_next_open_backtest


def bars():
    idx = pd.date_range("2024-01-01", periods=4, freq="B")
    return pd.DataFrame({
        "Open": [100, 110, 120, 130],
        "Close": [105, 115, 125, 135],
    }, index=idx)


def test_signal_executes_at_next_open_and_forces_close():
    data = bars()
    target = pd.Series([1, 1, 1, 1], index=data.index)
    result = run_next_open_backtest(
        data, target, initial_capital=10_000,
        commission_rate=0, slippage_rate=0
    )
    # First close signal buys at second bar open (110), not first close (105).
    expected_shares = 10_000 / 110
    assert result.final_equity == pytest.approx(expected_shares * 135)
    assert result.total_fills == 2  # entry + forced liquidation


def test_invalid_commission_rejected():
    data = bars()
    target = pd.Series([0, 0, 0, 0], index=data.index)
    with pytest.raises(ValueError):
        run_next_open_backtest(data, target, commission_rate=1.2)


def test_missing_signal_rejected():
    data = bars()
    target = pd.Series([0, 1, None, 1], index=data.index)
    with pytest.raises(ValueError):
        run_next_open_backtest(data, target)
