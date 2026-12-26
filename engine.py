"""Reference single-asset long/cash backtest with next-open execution."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    initial_capital: float
    final_equity: float
    total_return_pct: float
    cagr_pct: float | None
    max_drawdown_pct: float
    sharpe: float | None
    total_fills: int
    equity_curve: pd.Series


def run_next_open_backtest(
    bars: pd.DataFrame,
    target_position: pd.Series,
    *,
    initial_capital: float = 100_000.0,
    commission_rate: float = 0.001,
    slippage_rate: float = 0.0005,
    periods_per_year: int = 252,
    force_close: bool = True,
) -> BacktestResult:
    required = {"Open", "Close"}
    if not required.issubset(bars.columns):
        raise ValueError(f"bars must include {sorted(required)}")
    if initial_capital <= 0 or not math.isfinite(initial_capital):
        raise ValueError("initial_capital must be finite and positive")
    if not 0 <= commission_rate < 1:
        raise ValueError("commission_rate must be in [0, 1)")
    if not 0 <= slippage_rate < 1:
        raise ValueError("slippage_rate must be in [0, 1)")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if not bars.index.is_monotonic_increasing or bars.index.has_duplicates:
        raise ValueError("bars index must be sorted and unique")
    if bars.empty or bars[["Open", "Close"]].isna().any().any():
        raise ValueError("bars must be non-empty and contain valid prices")
    target = target_position.reindex(bars.index)
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError("target_position must contain only 0/1 for every bar")

    cash = float(initial_capital)
    shares = 0.0
    fills = 0
    equity = [initial_capital]
    equity_index = [bars.index[0]]
    # Signal known at close[t] executes at open[t+1].
    for i in range(1, len(bars)):
        desired = int(target.iloc[i - 1])
        open_price = float(bars["Open"].iloc[i])
        close_price = float(bars["Close"].iloc[i])
        if not math.isfinite(open_price) or not math.isfinite(close_price) or open_price <= 0 or close_price <= 0:
            raise ValueError("prices must be finite and positive")
        if desired == 1 and shares == 0:
            fill = open_price * (1 + slippage_rate)
            shares = cash / (fill * (1 + commission_rate))
            cash = 0.0
            fills += 1
        elif desired == 0 and shares > 0:
            fill = open_price * (1 - slippage_rate)
            cash = shares * fill * (1 - commission_rate)
            shares = 0.0
            fills += 1
        equity.append(cash + shares * close_price)
        equity_index.append(bars.index[i])

    if force_close and shares > 0:
        final_close = float(bars["Close"].iloc[-1])
        fill = final_close * (1 - slippage_rate)
        cash = shares * fill * (1 - commission_rate)
        shares = 0.0
        fills += 1
        equity[-1] = cash

    curve = pd.Series(equity, index=pd.Index(equity_index), dtype=float)
    final_equity = float(curve.iloc[-1])
    total_return = (final_equity / initial_capital - 1) * 100
    elapsed_days = (curve.index[-1] - curve.index[0]).total_seconds() / 86400 if len(curve) > 1 else 0
    cagr = None
    if elapsed_days > 0 and final_equity > 0:
        cagr = ((final_equity / initial_capital) ** (365.25 / elapsed_days) - 1) * 100
    peak = curve.cummax()
    drawdown = curve / peak - 1
    max_dd = float(drawdown.min() * 100)
    returns = curve.pct_change().dropna()
    sharpe = None
    if len(returns) > 1 and returns.std(ddof=1) > 0:
        sharpe = float(returns.mean() / returns.std(ddof=1) * np.sqrt(periods_per_year))
    return BacktestResult(
        initial_capital=round(initial_capital, 2),
        final_equity=round(final_equity, 2),
        total_return_pct=round(total_return, 4),
        cagr_pct=round(cagr, 4) if cagr is not None else None,
        max_drawdown_pct=round(max_dd, 4),
        sharpe=round(sharpe, 4) if sharpe is not None else None,
        total_fills=fills,
        equity_curve=curve,
    )
