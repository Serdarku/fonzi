"""Fonzi Backtest Motoru.

Beş hazır strateji ile geçmiş veri üzerinde komisyon dahil simülasyon,
Sharpe, Sortino, Max Drawdown, Win Rate, Profit Factor ve Al-Tut karşılaştırması üretir.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from fonzi.analysis.technical import enrich_dataframe
from fonzi.data.provider import MarketDataProvider
from fonzi.data.universe import normalize_symbol
from fonzi.models import BacktestSummary

STRATEGIES: dict[str, str] = {
    "rsi_mean_reversion": "RSI Ortalamaya Dönüş (RSI < 32 AL, RSI > 68 SAT)",
    "macd_cross": "MACD Sinyal Kesişimi (MACD > Sinyal AL, < Sinyal SAT)",
    "supertrend_follow": "SuperTrend Takip (SuperTrend AL/SAT yön değişimi)",
    "golden_cross": "Altın/Ölüm Kesişim (SMA20 > SMA50 AL, < SMA50 SAT)",
    "tilson_t3_trend": "Tilson T3 Trend Takip (Fiyat > T3 AL, < T3 SAT)",
}


def _generate_signals(edf: pd.DataFrame, strategy: str) -> pd.Series:
    """1 = pozisyonda (long), 0 = nakitte."""
    if strategy == "rsi_mean_reversion":
        sig = pd.Series(np.nan, index=edf.index)
        sig[edf["RSI14"] < 32] = 1.0
        sig[edf["RSI14"] > 68] = 0.0
        return sig.ffill().fillna(0.0)
    if strategy == "macd_cross":
        return (edf["MACD"] > edf["MACD_SIGNAL"]).astype(float).fillna(0.0)
    if strategy == "supertrend_follow":
        return (edf["SUPERTREND_DIR"] == 1).astype(float).fillna(0.0)
    if strategy == "golden_cross":
        return (edf["SMA20"] > edf["SMA50"]).astype(float).fillna(0.0)
    if strategy == "tilson_t3_trend":
        return (edf["Close"] > edf["T3"]).astype(float).fillna(0.0)
    raise ValueError(f"Bilinmeyen strateji: {strategy}. Geçerli: {', '.join(STRATEGIES.keys())}")


def run_backtest(
    symbol: str,
    strategy: str = "supertrend_follow",
    period: str = "1y",
    capital: float = 100_000.0,
    commission: float = 0.002,
    offline: bool | None = None,
    provider: MarketDataProvider | None = None,
) -> BacktestSummary:
    """Verilen hisse ve strateji için backtest çalıştırır."""
    sym = normalize_symbol(symbol)
    if strategy not in STRATEGIES:
        raise ValueError(f"Geçersiz strateji '{strategy}'. Seçenekler: {list(STRATEGIES.keys())}")

    prov = provider or MarketDataProvider(offline=offline)
    df, source = prov.get_history(sym, period=period, interval="1d")
    is_demo = source == "demo"

    if len(df) < 35:
        return BacktestSummary(
            symbol=sym,
            strategy=strategy,
            period=period,
            initial_capital=capital,
            final_capital=capital,
            total_return_pct=0.0,
            buy_hold_return_pct=0.0,
            alpha_pct=0.0,
            max_drawdown_pct=0.0,
            win_rate_pct=0.0,
            total_trades=0,
            is_demo=is_demo,
        )

    edf = enrich_dataframe(df)
    target_pos = _generate_signals(edf, strategy)

    cash = capital
    shares = 0.0
    in_pos = False
    entry_price = 0.0
    entry_date = ""
    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []

    closes = edf["Close"].to_numpy()
    dates = [d.strftime("%Y-%m-%d") for d in edf.index]
    signals = target_pos.to_numpy()

    for i in range(len(edf)):
        price = float(closes[i])
        dt = dates[i]
        # Bir önceki barın kapanış sinyaliyle bir sonraki barda işlem yap (look-ahead bias önleme)
        desired = int(signals[i - 1]) if i > 0 else 0

        if desired == 1 and not in_pos and price > 0:
            cost_per_share = price * (1.0 + commission)
            shares = cash / cost_per_share
            cash = 0.0
            in_pos = True
            entry_price = price
            entry_date = dt
        elif desired == 0 and in_pos:
            proceeds = shares * price * (1.0 - commission)
            pnl_pct = ((price * (1.0 - commission)) / (entry_price * (1.0 + commission)) - 1.0) * 100.0
            pnl_tl = proceeds - (shares * entry_price * (1.0 + commission))
            trades.append(
                {
                    "entry_date": entry_date,
                    "exit_date": dt,
                    "entry_price": round(entry_price, 2),
                    "exit_price": round(price, 2),
                    "pnl_pct": round(pnl_pct, 2),
                    "pnl_tl": round(pnl_tl, 2),
                }
            )
            cash = proceeds
            shares = 0.0
            in_pos = False

        equity = cash + shares * price
        equity_curve.append({"date": dt, "equity": round(equity, 2), "close": round(price, 2)})

    # Açık pozisyonu dönem sonunda işaretle
    final_equity = float(equity_curve[-1]["equity"])
    total_return_pct = ((final_equity - capital) / capital) * 100.0
    bh_return_pct = ((float(closes[-1]) - float(closes[0])) / float(closes[0])) * 100.0

    # Risk metrikleri
    eq_series = pd.Series([p["equity"] for p in equity_curve], dtype=float)
    daily_rets = eq_series.pct_change().dropna()
    running_max = eq_series.cummax()
    drawdown = (eq_series - running_max) / running_max
    max_dd_pct = float(drawdown.min() * 100.0) if not drawdown.empty else 0.0

    sharpe = None
    sortino = None
    if len(daily_rets) > 10 and daily_rets.std() > 0:
        sharpe = round(float((daily_rets.mean() / daily_rets.std()) * math.sqrt(252)), 2)
        downside = daily_rets[daily_rets < 0]
        if len(downside) > 2 and downside.std() > 0:
            sortino = round(float((daily_rets.mean() / downside.std()) * math.sqrt(252)), 2)

    years = max(len(edf) / 252.0, 0.1)
    cagr_pct = round((((final_equity / capital) ** (1.0 / years)) - 1.0) * 100.0, 2) if final_equity > 0 else -100.0

    wins = [t for t in trades if t["pnl_pct"] > 0]
    losses = [t for t in trades if t["pnl_pct"] <= 0]
    win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
    gross_profit = sum(t["pnl_tl"] for t in wins)
    gross_loss = abs(sum(t["pnl_tl"] for t in losses))
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (None if gross_profit == 0 else 99.0)

    return BacktestSummary(
        symbol=sym,
        strategy=strategy,
        period=period,
        initial_capital=round(capital, 2),
        final_capital=round(final_equity, 2),
        total_return_pct=round(total_return_pct, 2),
        buy_hold_return_pct=round(bh_return_pct, 2),
        alpha_pct=round(total_return_pct - bh_return_pct, 2),
        cagr_pct=cagr_pct,
        max_drawdown_pct=round(max_dd_pct, 2),
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        win_rate_pct=round(win_rate, 1),
        profit_factor=profit_factor,
        total_trades=len(trades),
        trades=trades[-30:],
        equity_curve=equity_curve[:: max(1, len(equity_curve) // 120)],
        is_demo=is_demo,
    )
