"""Deterministic, validated technical indicators for FONZI 2.0."""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_OHLCV = ("Open", "High", "Low", "Close", "Volume")


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("OHLCV data must be a non-empty DataFrame")
    missing = set(REQUIRED_OHLCV) - set(df.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")
    out = df.loc[:, REQUIRED_OHLCV].copy()
    if not out.index.is_monotonic_increasing:
        out = out.sort_index()
    if out.index.has_duplicates:
        raise ValueError("Duplicate timestamps are not allowed")
    for col in REQUIRED_OHLCV:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if out[list(REQUIRED_OHLCV)].isna().any().any():
        raise ValueError("OHLCV contains null or non-numeric values")
    if (out[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (out["Volume"] < 0).any():
        raise ValueError("Volume cannot be negative")
    invalid = (
        (out["High"] < out[["Open", "Close", "Low"]].max(axis=1))
        | (out["Low"] > out[["Open", "Close", "High"]].min(axis=1))
    )
    if invalid.any():
        raise ValueError("OHLC relationship is invalid")
    return out


def wilder_rma(series: pd.Series, period: int) -> pd.Series:
    if period < 1:
        raise ValueError("period must be >= 1")
    values = series.astype(float)
    out = pd.Series(np.nan, index=values.index, dtype=float)
    if len(values) < period:
        return out
    seed = values.iloc[:period].mean()
    out.iloc[period - 1] = seed
    for i in range(period, len(values)):
        out.iloc[i] = (out.iloc[i - 1] * (period - 1) + values.iloc[i]) / period
    return out


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    if period < 2:
        raise ValueError("RSI period must be >= 2")
    delta = close.astype(float).diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = wilder_rma(gains.iloc[1:], period)
    avg_loss = wilder_rma(losses.iloc[1:], period)
    avg_gain.index = close.index[1:]
    avg_loss.index = close.index[1:]
    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    both_zero = (avg_gain == 0) & (avg_loss == 0)
    only_gain = (avg_gain > 0) & (avg_loss == 0)
    only_loss = (avg_gain == 0) & (avg_loss > 0)
    result = result.mask(both_zero, 50.0).mask(only_gain, 100.0).mask(only_loss, 0.0)
    return result.reindex(close.index)


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    clean = validate_ohlcv(df)
    return wilder_rma(true_range(clean), period)


def adx(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    clean = validate_ohlcv(df)
    up = clean["High"].diff()
    down = -clean["Low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    plus_sm = wilder_rma(plus_dm, period)
    minus_sm = wilder_rma(minus_dm, period)
    atr_sm = atr(clean, period).replace(0, np.nan)
    plus_di = 100 * plus_sm / atr_sm
    minus_di = 100 * minus_sm / atr_sm
    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / denom
    adx_line = wilder_rma(dx, period)
    return adx_line, plus_di, minus_di
