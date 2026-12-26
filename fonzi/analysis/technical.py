"""Fonzi Teknik Analiz Motoru.

Çoklu indikatör teyidi ile trend, momentum, volatilite, hacim, pivot,
Fibonacci geri çekilme seviyeleri ve risk/getiri odaklı işlem planı üretir.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fonzi.config import settings
from fonzi.models import (
    IndicatorVote,
    PivotLevels,
    SignalLabel,
    TechnicalReport,
    TradePlan,
)


def _sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(window=n, min_periods=n).mean()


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def _wma(s: pd.Series, n: int) -> pd.Series:
    weights = np.arange(1, n + 1, dtype=float)
    return s.rolling(n).apply(lambda x: float(np.dot(x, weights) / weights.sum()), raw=True)


def _dema(s: pd.Series, n: int) -> pd.Series:
    e1 = _ema(s, n)
    e2 = _ema(e1, n)
    return 2 * e1 - e2


def _tema(s: pd.Series, n: int) -> pd.Series:
    e1 = _ema(s, n)
    e2 = _ema(e1, n)
    e3 = _ema(e2, n)
    return 3 * e1 - 3 * e2 + e3


def _tilson_t3(s: pd.Series, n: int = 5, v: float = 0.7) -> pd.Series:
    e1 = _ema(s, n)
    e2 = _ema(e1, n)
    e3 = _ema(e2, n)
    e4 = _ema(e3, n)
    e5 = _ema(e4, n)
    e6 = _ema(e5, n)
    c1 = -(v**3)
    c2 = 3 * (v**2) + 3 * (v**3)
    c3 = -6 * (v**2) - 3 * v - 3 * (v**3)
    c4 = 1 + 3 * v + (v**3) + 3 * (v**2)
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3


def _rsi(s: pd.Series, n: int = 14) -> pd.Series:
    delta = s.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(100.0).where(~(avg_gain.eq(0) & avg_loss.eq(0)), 50.0)


def _macd(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    line = _ema(s, fast) - _ema(s, slow)
    sig = _ema(line, signal)
    hist = line - sig
    return line, sig, hist


def _bollinger(s: pd.Series, n: int = 20, k: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    mid = _sma(s, n)
    std = s.rolling(n, min_periods=n).std()
    upper = mid + k * std
    lower = mid - k * std
    pct_b = (s - lower) / (upper - lower).replace(0, np.nan)
    bw = ((upper - lower) / mid.replace(0, np.nan)) * 100.0
    return upper, mid, lower, pct_b, bw


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()


def _adx(df: pd.DataFrame, n: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    high, low = df["High"], df["Low"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr = _atr(df, n).replace(0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean() / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    return adx, plus_di, minus_di


def _stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> tuple[pd.Series, pd.Series]:
    low_min = df["Low"].rolling(k_period, min_periods=k_period).min()
    high_max = df["High"].rolling(k_period, min_periods=k_period).max()
    k = 100.0 * (df["Close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    d = k.rolling(d_period, min_periods=d_period).mean()
    return k, d


def _supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> tuple[pd.Series, pd.Series]:
    atr = _atr(df, period)
    hl2 = (df["High"] + df["Low"]) / 2.0
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    upper = basic_upper.copy()
    lower = basic_lower.copy()
    direction = pd.Series(1, index=df.index, dtype=int)
    st = pd.Series(np.nan, index=df.index, dtype=float)
    close = df["Close"].to_numpy()
    bu = basic_upper.to_numpy()
    bl = basic_lower.to_numpy()
    u = upper.to_numpy(copy=True)
    l = lower.to_numpy(copy=True)
    d = direction.to_numpy(copy=True)
    st_arr = st.to_numpy(copy=True)

    for i in range(1, len(df)):
        if np.isnan(bu[i]) or np.isnan(bl[i]):
            continue
        if np.isnan(u[i - 1]):
            u[i] = bu[i]
            l[i] = bl[i]
            d[i] = 1
            st_arr[i] = l[i]
            continue
        u[i] = bu[i] if (bu[i] < u[i - 1] or close[i - 1] > u[i - 1]) else u[i - 1]
        l[i] = bl[i] if (bl[i] > l[i - 1] or close[i - 1] < l[i - 1]) else l[i - 1]
        if d[i - 1] == 1:
            if close[i] < l[i]:
                d[i] = -1
                st_arr[i] = u[i]
            else:
                d[i] = 1
                st_arr[i] = l[i]
        else:
            if close[i] > u[i]:
                d[i] = 1
                st_arr[i] = l[i]
            else:
                d[i] = -1
                st_arr[i] = u[i]

    return pd.Series(st_arr, index=df.index), pd.Series(d, index=df.index)


def _obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["Close"].diff().fillna(0.0))
    return (direction * df["Volume"].fillna(0.0)).cumsum()


def _rolling_vwap(df: pd.DataFrame, n: int = 20) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].fillna(0.0)
    return (tp * vol).rolling(n).sum() / vol.rolling(n).sum().replace(0, np.nan)


def _last(s: pd.Series) -> float | None:
    clean = s.dropna()
    if clean.empty:
        return None
    val = float(clean.iloc[-1])
    if np.isnan(val) or np.isinf(val):
        return None
    return round(val, 4)


def _score_to_signal(score: float) -> SignalLabel:
    if score >= 75:
        return "GÜÇLÜ AL"
    if score >= 58:
        return "AL"
    if score >= 42:
        return "NÖTR"
    if score >= 25:
        return "SAT"
    return "GÜÇLÜ SAT"


def _vote_weight(sig: SignalLabel) -> float:
    return {
        "GÜÇLÜ AL": 100.0,
        "AL": 75.0,
        "NÖTR": 50.0,
        "SAT": 25.0,
        "GÜÇLÜ SAT": 0.0,
    }[sig]


def compute_pivots(df: pd.DataFrame) -> PivotLevels | None:
    if df.empty:
        return None
    # Son 20 barlık veya son tam barlık pivot yerine klasik son bar + 5 barlık pencere yerine
    # son barın yüksek/düşük/kapanışı ile standart günlük/swing pivot
    bar = df.iloc[-2] if len(df) >= 2 else df.iloc[-1]
    h, l, c = float(bar["High"]), float(bar["Low"]), float(bar["Close"])
    p = (h + l + c) / 3.0
    rng = h - l
    return PivotLevels(
        pivot=round(p, 2),
        r1=round(2 * p - l, 2),
        r2=round(p + rng, 2),
        r3=round(h + 2 * (p - l), 2),
        s1=round(2 * p - h, 2),
        s2=round(p - rng, 2),
        s3=round(l - 2 * (h - p), 2),
        fib_r1=round(p + 0.382 * rng, 2),
        fib_r2=round(p + 0.618 * rng, 2),
        fib_s1=round(p - 0.382 * rng, 2),
        fib_s2=round(p - 0.618 * rng, 2),
    )


def compute_fibonacci(df: pd.DataFrame, lookback: int = 120) -> dict[str, float]:
    window = df.tail(lookback)
    if window.empty:
        return {}
    hi = float(window["High"].max())
    lo = float(window["Low"].min())
    diff = hi - lo
    if diff <= 0:
        return {}
    return {
        "0.0% (Zirve)": round(hi, 2),
        "23.6%": round(hi - 0.236 * diff, 2),
        "38.2%": round(hi - 0.382 * diff, 2),
        "50.0%": round(hi - 0.500 * diff, 2),
        "61.8% (Altın Oran)": round(hi - 0.618 * diff, 2),
        "78.6%": round(hi - 0.786 * diff, 2),
        "100.0% (Dip)": round(lo, 2),
    }


def enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """DataFrame üzerine tüm temel teknik indikatör sütunlarını ekler."""
    out = df.copy()
    c = out["Close"]
    out["SMA20"] = _sma(c, 20)
    out["SMA50"] = _sma(c, 50)
    out["SMA100"] = _sma(c, 100)
    out["SMA200"] = _sma(c, 200)
    out["EMA9"] = _ema(c, 9)
    out["EMA21"] = _ema(c, 21)
    out["EMA55"] = _ema(c, 55)
    out["WMA20"] = _wma(c, 20)
    out["DEMA20"] = _dema(c, 20)
    out["TEMA20"] = _tema(c, 20)
    out["T3"] = _tilson_t3(c, 5, 0.7)
    out["RSI14"] = _rsi(c, 14)
    out["MACD"], out["MACD_SIGNAL"], out["MACD_HIST"] = _macd(c)
    out["BB_UPPER"], out["BB_MID"], out["BB_LOWER"], out["BB_PCTB"], out["BB_BW"] = _bollinger(c)
    out["ATR14"] = _atr(out, 14)
    out["ADX14"], out["PLUS_DI"], out["MINUS_DI"] = _adx(out, 14)
    out["STOCH_K"], out["STOCH_D"] = _stochastic(out)
    out["SUPERTREND"], out["SUPERTREND_DIR"] = _supertrend(out)
    out["OBV"] = _obv(out)
    out["VWAP20"] = _rolling_vwap(out, 20)
    out["MOM10"] = c.diff(10)
    out["ROC10"] = c.pct_change(10) * 100.0
    return out


def analyze_technical(
    symbol: str,
    df: pd.DataFrame,
    is_demo: bool = False,
    chart_bars: int = 120,
) -> TechnicalReport:
    """OHLCV verisi üzerinden eksiksiz teknik analiz raporu üretir."""
    if df is None or len(df) < 20:
        last_p = float(df["Close"].iloc[-1]) if df is not None and not df.empty else 0.0
        return TechnicalReport(
            symbol=symbol,
            last_price=round(last_p, 2),
            score=50.0,
            signal="NÖTR",
            trend_status="Veri Yetersiz",
            volatility_status="Veri Yetersiz",
            volume_status="Veri Yetersiz",
            summary_tr="Sağlıklı teknik analiz için yeterli tarihsel bar bulunamadı (en az 20 bar gerekli).",
            is_demo=is_demo,
        )

    edf = enrich_dataframe(df)
    last_price = float(edf["Close"].iloc[-1])
    sma20 = _last(edf["SMA20"])
    sma50 = _last(edf["SMA50"])
    sma100 = _last(edf["SMA100"])
    sma200 = _last(edf["SMA200"])
    ema9 = _last(edf["EMA9"])
    ema21 = _last(edf["EMA21"])
    ema55 = _last(edf["EMA55"])
    t3 = _last(edf["T3"])
    rsi = _last(edf["RSI14"])
    macd = _last(edf["MACD"])
    macd_sig = _last(edf["MACD_SIGNAL"])
    macd_hist = _last(edf["MACD_HIST"])
    bb_upper = _last(edf["BB_UPPER"])
    bb_mid = _last(edf["BB_MID"])
    bb_lower = _last(edf["BB_LOWER"])
    bb_pctb = _last(edf["BB_PCTB"])
    bb_bw = _last(edf["BB_BW"])
    atr = _last(edf["ATR14"])
    adx = _last(edf["ADX14"])
    plus_di = _last(edf["PLUS_DI"])
    minus_di = _last(edf["MINUS_DI"])
    stoch_k = _last(edf["STOCH_K"])
    stoch_d = _last(edf["STOCH_D"])
    st_val = _last(edf["SUPERTREND"])
    st_dir = int(edf["SUPERTREND_DIR"].iloc[-1]) if not edf["SUPERTREND_DIR"].dropna().empty else 0
    vwap = _last(edf["VWAP20"])
    roc10 = _last(edf["ROC10"])

    votes: list[IndicatorVote] = []

    # --- TREND OYLARI ---
    if sma20 and sma50:
        if last_price > sma20 > sma50:
            sig: SignalLabel = "GÜÇLÜ AL"
            cmt = "Fiyat SMA20 ve SMA50 üzerinde, kısa-orta vade yükseliş dizilimi."
        elif last_price > sma50:
            sig = "AL"
            cmt = "Fiyat SMA50 üzerinde, ana orta vade destek korunuyor."
        elif last_price < sma20 < sma50:
            sig = "GÜÇLÜ SAT"
            cmt = "Fiyat SMA20 ve SMA50 altında, düşüş baskısı belirgin."
        else:
            sig = "SAT"
            cmt = "Fiyat SMA50 altında, zayıf seyir."
        votes.append(IndicatorVote(name="SMA 20/50", category="trend", value=round(sma20, 2), signal=sig, comment=cmt))

    if sma200:
        diff_pct = ((last_price - sma200) / sma200) * 100.0
        if sma50 and sma50 > sma200 and last_price > sma200:
            sig = "GÜÇLÜ AL"
            cmt = f"Golden Cross yapısı aktif, fiyat SMA200'ün %{diff_pct:.1f} üzerinde."
        elif last_price > sma200:
            sig = "AL"
            cmt = f"Uzun vade trend pozitif (SMA200'ün %{diff_pct:.1f} üzerinde)."
        elif sma50 and sma50 < sma200 and last_price < sma200:
            sig = "GÜÇLÜ SAT"
            cmt = f"Death Cross baskısı aktif, fiyat SMA200'ün %{diff_pct:.1f} altında."
        else:
            sig = "SAT"
            cmt = f"Fiyat SMA200'ün %{diff_pct:.1f} altında, temkinli olunmalı."
        votes.append(IndicatorVote(name="SMA 200", category="trend", value=round(sma200, 2), signal=sig, comment=cmt))

    if ema9 and ema21:
        if ema9 > ema21 and last_price > ema9:
            sig, cmt = "GÜÇLÜ AL", "Kısa vadeli EMA9 > EMA21 ve fiyat üzerinde; momentum canlı."
        elif ema9 > ema21:
            sig, cmt = "AL", "EMA9 > EMA21 pozitif kesişimi sürüyor."
        elif ema9 < ema21 and last_price < ema9:
            sig, cmt = "GÜÇLÜ SAT", "EMA9 < EMA21 ve fiyat altında; satış ivmesi sürüyor."
        else:
            sig, cmt = "SAT", "EMA9 < EMA21 negatif dizilim."
        votes.append(IndicatorVote(name="EMA 9/21", category="trend", value=round(ema9, 2), signal=sig, comment=cmt))

    if st_val is not None:
        if st_dir == 1:
            sig = "AL" if last_price > st_val * 1.01 else "NÖTR"
            cmt = f"SuperTrend AL konumunda (takip stop: {st_val:.2f} TL)."
        else:
            sig = "SAT" if last_price < st_val * 0.99 else "NÖTR"
            cmt = f"SuperTrend SAT konumunda (direnç: {st_val:.2f} TL)."
        votes.append(IndicatorVote(name="SuperTrend (10,3)", category="trend", value=round(st_val, 2), signal=sig, comment=cmt))

    if t3 is not None:
        if last_price > t3:
            sig, cmt = "AL", f"Fiyat Tilson T3 ({t3:.2f}) üzerinde, trend akışı pozitif."
        else:
            sig, cmt = "SAT", f"Fiyat Tilson T3 ({t3:.2f}) altında, düzeltme sinyali."
        votes.append(IndicatorVote(name="Tilson T3", category="trend", value=round(t3, 2), signal=sig, comment=cmt))

    if adx is not None and plus_di is not None and minus_di is not None:
        if adx >= 25 and plus_di > minus_di:
            sig, cmt = "GÜÇLÜ AL", f"Güçlü yükseliş trendi (ADX={adx:.1f}, +DI>{minus_di:.1f})."
        elif adx >= 25 and minus_di > plus_di:
            sig, cmt = "GÜÇLÜ SAT", f"Güçlü düşüş trendi (ADX={adx:.1f}, -DI>{plus_di:.1f})."
        else:
            sig, cmt = "NÖTR", f"Zayıf/yatay trend gücü (ADX={adx:.1f})."
        votes.append(IndicatorVote(name="ADX (14)", category="trend", value=round(adx, 2), signal=sig, comment=cmt))

    # --- MOMENTUM OYLARI ---
    if rsi is not None:
        if rsi < 30:
            sig, cmt = "GÜÇLÜ AL", f"RSI={rsi:.1f} aşırı satım bölgesinde; tepki alımı potansiyeli."
        elif 45 <= rsi <= 65:
            sig, cmt = "AL", f"RSI={rsi:.1f} sağlıklı boğa momentumu bölgesinde."
        elif rsi > 75:
            sig, cmt = "SAT", f"RSI={rsi:.1f} aşırı alım bölgesinde; kar realizasyonu riski."
        elif rsi < 40:
            sig, cmt = "SAT", f"RSI={rsi:.1f} zayıf momentum."
        else:
            sig, cmt = "NÖTR", f"RSI={rsi:.1f} dengeli bölgede."
        votes.append(IndicatorVote(name="RSI (14)", category="momentum", value=round(rsi, 2), signal=sig, comment=cmt))

    if macd is not None and macd_sig is not None and macd_hist is not None:
        prev_hist = float(edf["MACD_HIST"].iloc[-2]) if len(edf) >= 2 and pd.notna(edf["MACD_HIST"].iloc[-2]) else macd_hist
        if macd > macd_sig and macd_hist > prev_hist:
            sig, cmt = "GÜÇLÜ AL", "MACD sinyal üzerinde ve histogram güçleniyor."
        elif macd > macd_sig:
            sig, cmt = "AL", "MACD sinyal çizgisinin üzerinde pozitif."
        elif macd < macd_sig and macd_hist < prev_hist:
            sig, cmt = "GÜÇLÜ SAT", "MACD sinyal altında ve histogram negatif genişliyor."
        else:
            sig, cmt = "SAT", "MACD sinyal çizgisinin altında."
        votes.append(IndicatorVote(name="MACD (12,26,9)", category="momentum", value=round(macd, 3), signal=sig, comment=cmt))

    if stoch_k is not None and stoch_d is not None:
        if stoch_k < 20 and stoch_k > stoch_d:
            sig, cmt = "GÜÇLÜ AL", f"Stochastic aşırı satımdan yukarı kesiyor (%K={stoch_k:.1f})."
        elif stoch_k > 80 and stoch_k < stoch_d:
            sig, cmt = "SAT", f"Stochastic aşırı alımdan aşağı dönüyor (%K={stoch_k:.1f})."
        elif stoch_k > stoch_d:
            sig, cmt = "AL", f"Stochastic pozitif (%K={stoch_k:.1f} > %D={stoch_d:.1f})."
        else:
            sig, cmt = "SAT", f"Stochastic negatif (%K={stoch_k:.1f} < %D={stoch_d:.1f})."
        votes.append(IndicatorVote(name="Stochastic (14,3)", category="momentum", value=round(stoch_k, 1), signal=sig, comment=cmt))

    if roc10 is not None:
        if roc10 > 6:
            sig, cmt = "AL", f"10 günlük getiri ivmesi güçlü (%{roc10:.1f})."
        elif roc10 < -6:
            sig, cmt = "SAT", f"10 günlük getiri ivmesi zayıf (%{roc10:.1f})."
        else:
            sig, cmt = "NÖTR", f"10 günlük momentum yatay (%{roc10:.1f})."
        votes.append(IndicatorVote(name="ROC (10)", category="momentum", value=round(roc10, 2), signal=sig, comment=cmt))

    # --- VOLATİLİTE OYLARI ---
    if bb_pctb is not None and bb_bw is not None:
        if bb_pctb <= 0.12:
            sig, cmt = "AL", f"Fiyat alt Bollinger bandına yakın (%B={bb_pctb:.2f})."
        elif bb_pctb >= 0.92:
            sig, cmt = "SAT", f"Fiyat üst Bollinger bandında (%B={bb_pctb:.2f}), düzeltme riski."
        elif bb_pctb >= 0.50:
            sig, cmt = "AL", f"Fiyat orta bandın üstünde (%B={bb_pctb:.2f})."
        else:
            sig, cmt = "NÖTR", f"Fiyat Bollinger alt yarıda (%B={bb_pctb:.2f})."
        votes.append(IndicatorVote(name="Bollinger (20,2)", category="volatility", value=round(bb_pctb, 2), signal=sig, comment=cmt))

    # --- HACİM OYLARI ---
    obv_s = edf["OBV"].dropna()
    if len(obv_s) >= 20:
        obv_slope = float(obv_s.iloc[-1] - obv_s.iloc[-15])
        vol_ratio = (
            float(edf["Volume"].tail(5).mean() / edf["Volume"].tail(20).mean())
            if float(edf["Volume"].tail(20).mean() or 0) > 0
            else 1.0
        )
        if obv_slope > 0 and vol_ratio >= 1.05:
            sig, cmt = "GÜÇLÜ AL", f"OBV yukarı eğilimli ve hacim ortalamanın {vol_ratio:.2f}x üstünde."
        elif obv_slope > 0:
            sig, cmt = "AL", "OBV birikim eğiliminde."
        elif obv_slope < 0 and vol_ratio >= 1.15:
            sig, cmt = "SAT", f"OBV düşüşte ve hacim satışları destekliyor ({vol_ratio:.2f}x)."
        else:
            sig, cmt = "NÖTR", "Hacim/OBV nötr görünümde."
        votes.append(IndicatorVote(name="OBV & Hacim", category="volume", value=round(vol_ratio, 2), signal=sig, comment=cmt))
        volume_status = (
            f"Güçlü Birikim ({vol_ratio:.2f}x)" if obv_slope > 0 and vol_ratio >= 1.1
            else f"Dağıtım Riski ({vol_ratio:.2f}x)" if obv_slope < 0 and vol_ratio >= 1.1
            else f"Dengeli ({vol_ratio:.2f}x)"
        )
    else:
        volume_status = "Veri Yetersiz"

    if vwap is not None:
        if last_price > vwap:
            votes.append(IndicatorVote(name="VWAP (20)", category="volume", value=round(vwap, 2), signal="AL", comment=f"Fiyat 20g VWAP ({vwap:.2f}) üzerinde; alıcılar baskın."))
        else:
            votes.append(IndicatorVote(name="VWAP (20)", category="volume", value=round(vwap, 2), signal="SAT", comment=f"Fiyat 20g VWAP ({vwap:.2f}) altında; satıcılar baskın."))

    # Skor hesapla
    if votes:
        cat_weights = {"trend": 1.35, "momentum": 1.0, "volatility": 0.75, "volume": 0.9}
        num = sum(_vote_weight(v.signal) * cat_weights[v.category] for v in votes)
        den = sum(cat_weights[v.category] for v in votes)
        score = round(num / den, 1)
    else:
        score = 50.0

    buy_votes = sum(1 for v in votes if v.signal in ("GÜÇLÜ AL", "AL"))
    neutral_votes = sum(1 for v in votes if v.signal == "NÖTR")
    sell_votes = sum(1 for v in votes if v.signal in ("SAT", "GÜÇLÜ SAT"))
    overall_sig = _score_to_signal(score)

    # Trend / Volatilite özet etiketleri
    if score >= 70 and st_dir == 1:
        trend_status = "Güçlü Yükseliş Trendi"
    elif score >= 56:
        trend_status = "Yukarı Eğilimli"
    elif score <= 30 and st_dir == -1:
        trend_status = "Güçlü Düşüş Trendi"
    elif score <= 44:
        trend_status = "Aşağı Eğilimli"
    else:
        trend_status = "Yatay / Konsolidasyon"

    atr_pct = (atr / last_price * 100.0) if (atr and last_price > 0) else None
    if bb_bw is not None and bb_bw < 8:
        volatility_status = f"Sıkışma (BB Bant %{bb_bw:.1f}) — Sert Kırılım Yakın Olabilir"
    elif atr_pct is not None and atr_pct > 4.0:
        volatility_status = f"Yüksek Volatilite (ATR %{atr_pct:.1f})"
    elif atr_pct is not None and atr_pct < 1.8:
        volatility_status = f"Düşük Volatilite (ATR %{atr_pct:.1f})"
    else:
        volatility_status = f"Orta Volatilite (ATR %{atr_pct:.1f})" if atr_pct is not None else "Orta"

    # Pivot & Fibonacci
    pivots = compute_pivots(edf)
    fibs = compute_fibonacci(edf)

    recent_low = float(edf["Low"].tail(20).min())
    recent_high = float(edf["High"].tail(20).max())
    raw_supports = [x for x in [pivots.s1 if pivots else None, pivots.s2 if pivots else None, sma50, sma200, recent_low, st_val if st_dir == 1 else None] if x and x < last_price]
    raw_resistances = [x for x in [pivots.r1 if pivots else None, pivots.r2 if pivots else None, recent_high, bb_upper, st_val if st_dir == -1 else None] if x and x > last_price]

    supports = sorted({round(x, 2) for x in raw_supports}, reverse=True)[:4]
    resistances = sorted({round(x, 2) for x in raw_resistances})[:4]

    # Risk/getiri işlem planı (ATR tabanlı)
    trade_plan = None
    if atr and atr > 0:
        entry_low = round(max(last_price - 0.5 * atr, supports[0] if supports else last_price * 0.97), 2)
        entry_high = round(last_price + 0.15 * atr, 2)
        stop_loss = round(last_price - 2.0 * atr, 2)
        if st_dir == 1 and st_val and st_val < last_price and (last_price - st_val) <= 3.0 * atr:
            stop_loss = round(min(stop_loss, st_val * 0.99), 2)
        risk = max(last_price - stop_loss, 0.01)
        t1 = round(last_price + 1.8 * risk, 2)
        t2 = round(last_price + 3.0 * risk, 2)
        t3 = round(last_price + 4.5 * risk, 2)
        risk_pct = round((risk / last_price) * 100.0, 2)
        suggested_pos = round(min(25.0, (settings.default_risk_per_trade * 100.0) / max(risk_pct / 100.0, 0.01)), 1)
        trade_plan = TradePlan(
            entry_low=entry_low,
            entry_high=entry_high,
            stop_loss=stop_loss,
            target_1=t1,
            target_2=t2,
            target_3=t3,
            risk_reward_t1=round((t1 - last_price) / risk, 2),
            risk_reward_t2=round((t2 - last_price) / risk, 2),
            risk_pct=risk_pct,
            atr_14=round(atr, 2),
            suggested_position_pct=suggested_pos,
        )

    # Dashboard grafiği için seri verisi
    tail = edf.tail(chart_bars)
    def _tolist(col: str) -> list[float | None]:
        return [None if pd.isna(v) else round(float(v), 2) for v in tail[col].tolist()]

    series = {
        "dates": [d.strftime("%Y-%m-%d") for d in tail.index],
        "open": _tolist("Open"),
        "high": _tolist("High"),
        "low": _tolist("Low"),
        "close": _tolist("Close"),
        "volume": [0 if pd.isna(v) else int(v) for v in tail["Volume"].tolist()],
        "sma20": _tolist("SMA20"),
        "sma50": _tolist("SMA50"),
        "ema21": _tolist("EMA21"),
        "bb_upper": _tolist("BB_UPPER"),
        "bb_lower": _tolist("BB_LOWER"),
        "supertrend": _tolist("SUPERTREND"),
        "rsi": _tolist("RSI14"),
        "macd": _tolist("MACD"),
        "macd_signal": _tolist("MACD_SIGNAL"),
        "macd_hist": _tolist("MACD_HIST"),
    }

    indicators = {
        "SMA20": round(sma20, 2) if sma20 else None,
        "SMA50": round(sma50, 2) if sma50 else None,
        "SMA100": round(sma100, 2) if sma100 else None,
        "SMA200": round(sma200, 2) if sma200 else None,
        "EMA9": round(ema9, 2) if ema9 else None,
        "EMA21": round(ema21, 2) if ema21 else None,
        "EMA55": round(ema55, 2) if ema55 else None,
        "TilsonT3": round(t3, 2) if t3 else None,
        "SuperTrend": round(st_val, 2) if st_val else None,
        "SuperTrend_Yon": "AL" if st_dir == 1 else ("SAT" if st_dir == -1 else "NÖTR"),
        "RSI14": round(rsi, 2) if rsi is not None else None,
        "MACD": round(macd, 3) if macd is not None else None,
        "MACD_Signal": round(macd_sig, 3) if macd_sig is not None else None,
        "MACD_Hist": round(macd_hist, 3) if macd_hist is not None else None,
        "Stoch_K": round(stoch_k, 2) if stoch_k is not None else None,
        "Stoch_D": round(stoch_d, 2) if stoch_d is not None else None,
        "ADX14": round(adx, 2) if adx is not None else None,
        "ATR14": round(atr, 2) if atr is not None else None,
        "ATR_Pct": round(atr_pct, 2) if atr_pct is not None else None,
        "BB_Upper": round(bb_upper, 2) if bb_upper else None,
        "BB_Mid": round(bb_mid, 2) if bb_mid else None,
        "BB_Lower": round(bb_lower, 2) if bb_lower else None,
        "BB_PctB": round(bb_pctb, 2) if bb_pctb is not None else None,
        "BB_Bandwidth": round(bb_bw, 2) if bb_bw is not None else None,
        "VWAP20": round(vwap, 2) if vwap else None,
        "ROC10": round(roc10, 2) if roc10 is not None else None,
    }

    summary_tr = (
        f"{symbol} teknik puanı {score:.1f}/100 ({overall_sig}). "
        f"Trend: {trend_status}. {buy_votes} al, {neutral_votes} nötr, {sell_votes} sat oyu var. "
        f"Volatilite: {volatility_status}. Hacim: {volume_status}."
    )

    return TechnicalReport(
        symbol=symbol,
        last_price=round(last_price, 2),
        score=score,
        signal=overall_sig,
        trend_status=trend_status,
        volatility_status=volatility_status,
        volume_status=volume_status,
        indicators=indicators,
        votes=votes,
        buy_votes=buy_votes,
        neutral_votes=neutral_votes,
        sell_votes=sell_votes,
        pivots=pivots,
        fibonacci_retracements=fibs,
        support_levels=supports,
        resistance_levels=resistances,
        trade_plan=trade_plan,
        series=series,
        summary_tr=summary_tr,
        is_demo=is_demo,
    )
