"""Çevrimdışı / Demo modu için deterministik örnek BIST100, TEFAS ve makro verileri.

ÖNEMLİ: Bu veriler yalnızca ağ erişimi olmadığında veya `--offline` modu seçildiğinde
kullanılır ve tüm çıktılarda açıkça `DEMO / ÇEVRİMDIŞI VERİ` olarak etiketlenir.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from fonzi.data.universe import BIST100_CORE, POPULAR_FUNDS, normalize_symbol

# Temsili temel profil verileri (eğitim / demo amaçlıdır, gerçek anlık piyasa verisi değildir)
SAMPLE_PROFILES: dict[str, dict[str, Any]] = {
    "THYAO": {
        "price": 318.50, "pe": 5.4, "pb": 0.92, "ev_ebitda": 4.8, "roe": 21.4, "roa": 8.9,
        "net_margin": 14.8, "gross_margin": 24.5, "debt_to_equity": 0.85, "current_ratio": 1.18,
        "dividend_yield": 0.0, "eps": 58.98, "bvps": 346.2, "revenue_growth": 34.2,
        "earnings_growth": 18.5, "free_cashflow": 62_000_000_000, "market_cap": 439_500_000_000,
        "beta": 1.12, "target_price": 435.0, "recommendation": "buy", "analyst_count": 14,
        "trend_bias": 0.0014, "vol": 0.021,
    },
    "GARAN": {
        "price": 134.20, "pe": 5.9, "pb": 1.65, "ev_ebitda": None, "roe": 31.2, "roa": 3.4,
        "net_margin": 27.5, "gross_margin": 42.0, "debt_to_equity": 0.45, "current_ratio": None,
        "dividend_yield": 3.2, "eps": 22.75, "bvps": 81.3, "revenue_growth": 41.0,
        "earnings_growth": 29.0, "free_cashflow": 48_000_000_000, "market_cap": 563_600_000_000,
        "beta": 1.18, "target_price": 168.0, "recommendation": "strong_buy", "analyst_count": 12,
        "trend_bias": 0.0016, "vol": 0.024,
    },
    "AKBNK": {
        "price": 68.40, "pe": 6.1, "pb": 1.38, "ev_ebitda": None, "roe": 25.4, "roa": 2.6,
        "net_margin": 24.1, "gross_margin": 38.0, "debt_to_equity": 0.48, "current_ratio": None,
        "dividend_yield": 3.8, "eps": 11.21, "bvps": 49.6, "revenue_growth": 38.0,
        "earnings_growth": 21.0, "free_cashflow": 36_000_000_000, "market_cap": 355_700_000_000,
        "beta": 1.22, "target_price": 86.0, "recommendation": "buy", "analyst_count": 13,
        "trend_bias": 0.0011, "vol": 0.025,
    },
    "ASELS": {
        "price": 84.75, "pe": 19.4, "pb": 2.68, "ev_ebitda": 13.5, "roe": 15.8, "roa": 7.6,
        "net_margin": 16.4, "gross_margin": 31.2, "debt_to_equity": 0.34, "current_ratio": 1.85,
        "dividend_yield": 0.6, "eps": 4.37, "bvps": 31.6, "revenue_growth": 48.5,
        "earnings_growth": 32.0, "free_cashflow": 14_500_000_000, "market_cap": 386_400_000_000,
        "beta": 0.94, "target_price": 102.0, "recommendation": "buy", "analyst_count": 10,
        "trend_bias": 0.0018, "vol": 0.022,
    },
    "BIMAS": {
        "price": 542.00, "pe": 14.8, "pb": 3.12, "ev_ebitda": 9.4, "roe": 23.8, "roa": 11.2,
        "net_margin": 4.6, "gross_margin": 18.2, "debt_to_equity": 0.28, "current_ratio": 1.12,
        "dividend_yield": 2.4, "eps": 36.62, "bvps": 173.7, "revenue_growth": 52.0,
        "earnings_growth": 26.0, "free_cashflow": 22_000_000_000, "market_cap": 329_100_000_000,
        "beta": 0.72, "target_price": 665.0, "recommendation": "strong_buy", "analyst_count": 11,
        "trend_bias": 0.0013, "vol": 0.018,
    },
    "TUPRS": {
        "price": 162.80, "pe": 7.4, "pb": 1.24, "ev_ebitda": 4.1, "roe": 18.2, "roa": 9.4,
        "net_margin": 7.2, "gross_margin": 14.5, "debt_to_equity": 0.22, "current_ratio": 1.62,
        "dividend_yield": 8.6, "eps": 22.00, "bvps": 131.3, "revenue_growth": 18.0,
        "earnings_growth": 9.5, "free_cashflow": 39_000_000_000, "market_cap": 313_600_000_000,
        "beta": 0.89, "target_price": 218.0, "recommendation": "buy", "analyst_count": 12,
        "trend_bias": 0.0007, "vol": 0.020,
    },
    "EREGL": {
        "price": 28.60, "pe": 13.5, "pb": 0.84, "ev_ebitda": 7.8, "roe": 7.2, "roa": 4.1,
        "net_margin": 6.4, "gross_margin": 13.8, "debt_to_equity": 0.39, "current_ratio": 1.74,
        "dividend_yield": 3.5, "eps": 2.12, "bvps": 34.0, "revenue_growth": 11.2,
        "earnings_growth": 4.5, "free_cashflow": 11_000_000_000, "market_cap": 200_200_000_000,
        "beta": 0.96, "target_price": 34.5, "recommendation": "hold", "analyst_count": 9,
        "trend_bias": -0.0002, "vol": 0.023,
    },
    "KCHOL": {
        "price": 204.60, "pe": 6.8, "pb": 0.96, "ev_ebitda": 5.2, "roe": 16.5, "roa": 5.8,
        "net_margin": 9.2, "gross_margin": 20.1, "debt_to_equity": 0.56, "current_ratio": 1.38,
        "dividend_yield": 3.1, "eps": 30.09, "bvps": 213.1, "revenue_growth": 29.0,
        "earnings_growth": 14.0, "free_cashflow": 44_000_000_000, "market_cap": 518_900_000_000,
        "beta": 1.05, "target_price": 274.0, "recommendation": "strong_buy", "analyst_count": 11,
        "trend_bias": 0.0010, "vol": 0.020,
    },
    "SAHOL": {
        "price": 98.40, "pe": 6.2, "pb": 0.78, "ev_ebitda": 4.9, "roe": 14.1, "roa": 4.6,
        "net_margin": 11.4, "gross_margin": 22.0, "debt_to_equity": 0.52, "current_ratio": 1.41,
        "dividend_yield": 3.9, "eps": 15.87, "bvps": 126.2, "revenue_growth": 26.4,
        "earnings_growth": 12.2, "free_cashflow": 28_000_000_000, "market_cap": 206_700_000_000,
        "beta": 1.04, "target_price": 135.0, "recommendation": "buy", "analyst_count": 10,
        "trend_bias": 0.0009, "vol": 0.021,
    },
    "SISE": {
        "price": 46.80, "pe": 11.4, "pb": 0.74, "ev_ebitda": 8.6, "roe": 7.9, "roa": 3.8,
        "net_margin": 7.1, "gross_margin": 25.4, "debt_to_equity": 0.68, "current_ratio": 1.49,
        "dividend_yield": 1.8, "eps": 4.11, "bvps": 63.2, "revenue_growth": 14.5,
        "earnings_growth": -6.0, "free_cashflow": 6_500_000_000, "market_cap": 143_300_000_000,
        "beta": 0.91, "target_price": 56.0, "recommendation": "hold", "analyst_count": 8,
        "trend_bias": -0.0003, "vol": 0.019,
    },
    "PGSUS": {
        "price": 256.00, "pe": 8.1, "pb": 1.45, "ev_ebitda": 5.9, "roe": 19.6, "roa": 7.4,
        "net_margin": 13.5, "gross_margin": 26.8, "debt_to_equity": 1.12, "current_ratio": 1.24,
        "dividend_yield": 0.0, "eps": 31.60, "bvps": 176.6, "revenue_growth": 42.0,
        "earnings_growth": 24.5, "free_cashflow": 18_000_000_000, "market_cap": 128_000_000_000,
        "beta": 1.16, "target_price": 328.0, "recommendation": "buy", "analyst_count": 10,
        "trend_bias": 0.0015, "vol": 0.026,
    },
    "FROTO": {
        "price": 1045.00, "pe": 9.6, "pb": 3.45, "ev_ebitda": 7.2, "roe": 36.4, "roa": 14.2,
        "net_margin": 8.9, "gross_margin": 15.6, "debt_to_equity": 0.64, "current_ratio": 1.29,
        "dividend_yield": 5.8, "eps": 108.85, "bvps": 302.9, "revenue_growth": 31.0,
        "earnings_growth": 17.5, "free_cashflow": 31_000_000_000, "market_cap": 366_700_000_000,
        "beta": 0.88, "target_price": 1310.0, "recommendation": "strong_buy", "analyst_count": 12,
        "trend_bias": 0.0012, "vol": 0.020,
    },
    "MGROS": {
        "price": 512.00, "pe": 13.1, "pb": 2.95, "ev_ebitda": 6.4, "roe": 24.9, "roa": 7.8,
        "net_margin": 3.9, "gross_margin": 22.8, "debt_to_equity": 0.72, "current_ratio": 0.98,
        "dividend_yield": 1.6, "eps": 39.08, "bvps": 173.6, "revenue_growth": 56.0,
        "earnings_growth": 28.0, "free_cashflow": 15_200_000_000, "market_cap": 92_700_000_000,
        "beta": 0.79, "target_price": 640.0, "recommendation": "buy", "analyst_count": 9,
        "trend_bias": 0.0015, "vol": 0.021,
    },
    "TCELL": {
        "price": 98.20, "pe": 9.8, "pb": 1.18, "ev_ebitda": 4.2, "roe": 13.6, "roa": 6.5,
        "net_margin": 14.2, "gross_margin": 37.5, "debt_to_equity": 0.44, "current_ratio": 1.35,
        "dividend_yield": 4.2, "eps": 10.02, "bvps": 83.2, "revenue_growth": 37.0,
        "earnings_growth": 22.0, "free_cashflow": 24_500_000_000, "market_cap": 216_000_000_000,
        "beta": 0.85, "target_price": 128.0, "recommendation": "strong_buy", "analyst_count": 11,
        "trend_bias": 0.0013, "vol": 0.019,
    },
    "TOASO": {
        "price": 238.40, "pe": 10.4, "pb": 2.15, "ev_ebitda": 6.8, "roe": 21.8, "roa": 9.6,
        "net_margin": 8.4, "gross_margin": 14.9, "debt_to_equity": 0.41, "current_ratio": 1.54,
        "dividend_yield": 6.4, "eps": 22.92, "bvps": 110.9, "revenue_growth": 16.0,
        "earnings_growth": -4.0, "free_cashflow": 11_800_000_000, "market_cap": 119_200_000_000,
        "beta": 0.92, "target_price": 295.0, "recommendation": "buy", "analyst_count": 10,
        "trend_bias": 0.0004, "vol": 0.022,
    },
    "PETKM": {
        "price": 21.40, "pe": 28.5, "pb": 0.98, "ev_ebitda": 18.2, "roe": 3.4, "roa": 1.5,
        "net_margin": 1.8, "gross_margin": 6.9, "debt_to_equity": 0.96, "current_ratio": 1.05,
        "dividend_yield": 0.0, "eps": 0.75, "bvps": 21.8, "revenue_growth": 8.0,
        "earnings_growth": -24.0, "free_cashflow": -2_100_000_000, "market_cap": 54_200_000_000,
        "beta": 1.08, "target_price": 22.0, "recommendation": "hold", "analyst_count": 7,
        "trend_bias": -0.0008, "vol": 0.027,
    },
    "HEKTS": {
        "price": 4.25, "pe": None, "pb": 2.40, "ev_ebitda": 38.0, "roe": -11.4, "roa": -4.8,
        "net_margin": -14.2, "gross_margin": 12.1, "debt_to_equity": 1.68, "current_ratio": 0.84,
        "dividend_yield": 0.0, "eps": -0.42, "bvps": 1.77, "revenue_growth": -9.0,
        "earnings_growth": -45.0, "free_cashflow": -3_400_000_000, "market_cap": 35_800_000_000,
        "beta": 1.32, "target_price": 3.8, "recommendation": "sell", "analyst_count": 5,
        "trend_bias": -0.0019, "vol": 0.032,
    },
    "SASA": {
        "price": 4.82, "pe": 32.0, "pb": 1.92, "ev_ebitda": 16.5, "roe": 5.8, "roa": 2.1,
        "net_margin": 3.4, "gross_margin": 14.0, "debt_to_equity": 1.42, "current_ratio": 0.92,
        "dividend_yield": 0.0, "eps": 0.15, "bvps": 2.51, "revenue_growth": 12.0,
        "earnings_growth": -18.0, "free_cashflow": -4_200_000_000, "market_cap": 208_000_000_000,
        "beta": 1.36, "target_price": 4.6, "recommendation": "hold", "analyst_count": 4,
        "trend_bias": -0.0011, "vol": 0.033,
    },
}


def _seed_for(symbol: str) -> int:
    digest = hashlib.sha256(f"fonzi-demo-{symbol}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _period_to_days(period: str) -> int:
    mapping = {
        "1mo": 22, "1ay": 22, "3mo": 66, "3ay": 66,
        "6mo": 130, "6ay": 130, "1y": 252, "2y": 504, "5y": 1260,
    }
    return mapping.get(period.lower(), 252)


def get_sample_profile(symbol: str) -> dict[str, Any]:
    sym = normalize_symbol(symbol)
    meta = BIST100_CORE.get(sym, {"name": sym, "sector": "Sanayi"})
    if sym in SAMPLE_PROFILES:
        base = dict(SAMPLE_PROFILES[sym])
    else:
        rng = np.random.default_rng(_seed_for(sym))
        price = round(float(rng.uniform(18, 260)), 2)
        pe = round(float(rng.uniform(5.5, 22.0)), 2)
        pb = round(float(rng.uniform(0.8, 3.2)), 2)
        eps = round(price / pe, 2)
        bvps = round(price / pb, 2)
        base = {
            "price": price,
            "pe": pe,
            "pb": pb,
            "ev_ebitda": round(float(rng.uniform(4.5, 14.0)), 2),
            "roe": round(float(rng.uniform(8.0, 28.0)), 2),
            "roa": round(float(rng.uniform(3.0, 12.0)), 2),
            "net_margin": round(float(rng.uniform(4.0, 18.0)), 2),
            "gross_margin": round(float(rng.uniform(14.0, 36.0)), 2),
            "debt_to_equity": round(float(rng.uniform(0.25, 1.15)), 2),
            "current_ratio": round(float(rng.uniform(1.0, 2.1)), 2),
            "dividend_yield": round(float(rng.uniform(0.0, 5.5)), 2),
            "eps": eps,
            "bvps": bvps,
            "revenue_growth": round(float(rng.uniform(12.0, 48.0)), 2),
            "earnings_growth": round(float(rng.uniform(-5.0, 30.0)), 2),
            "free_cashflow": round(float(rng.uniform(1e9, 18e9)), 0),
            "market_cap": round(float(rng.uniform(18e9, 180e9)), 0),
            "beta": round(float(rng.uniform(0.75, 1.30)), 2),
            "target_price": round(price * float(rng.uniform(0.95, 1.35)), 2),
            "recommendation": "buy" if pe < 12 else "hold",
            "analyst_count": int(rng.integers(3, 10)),
            "trend_bias": float(rng.uniform(-0.0005, 0.0014)),
            "vol": float(rng.uniform(0.018, 0.029)),
        }
    return {"symbol": sym, "name": meta["name"], "sector": meta["sector"], **base}


def build_sample_history(symbol: str, period: str = "1y") -> pd.DataFrame:
    """Deterministik, gerçekçi OHLCV günlük barları üretir (tüm dönemlerde son bar tutarlıdır)."""
    prof = get_sample_profile(symbol)
    days = _period_to_days(period)
    total_days = max(504, days)
    rng = np.random.default_rng(_seed_for(f"{prof['symbol']}-ohlcv"))

    # Bugünden geriye iş günleri
    end_date = datetime.now().date()
    dates: list[datetime] = []
    cursor = end_date
    while len(dates) < total_days:
        if cursor.weekday() < 5:
            dates.append(datetime(cursor.year, cursor.month, cursor.day))
        cursor -= timedelta(days=1)
    dates.reverse()

    drift = float(prof.get("trend_bias", 0.0008))
    sigma = float(prof.get("vol", 0.022))

    # Hafif dalgalı rejim üret
    t = np.linspace(0, 4.0 * np.pi, total_days)
    seasonal = 0.0022 * np.sin(t) + 0.0012 * np.cos(2.3 * t)
    returns = rng.normal(drift, sigma, total_days) + seasonal

    raw_close = np.cumprod(1.0 + returns)
    target_last = float(prof["price"])
    close = raw_close * (target_last / raw_close[-1])

    spread = np.abs(rng.normal(0.012, 0.008, total_days))
    open_ = np.roll(close, 1) * (1.0 + rng.normal(0, 0.005, total_days))
    open_[0] = close[0] * 0.995
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread * 0.9)

    base_vol = max(1_500_000, int(prof.get("market_cap", 1e11) / (target_last * 280)))
    vol_noise = rng.lognormal(0.0, 0.35, total_days)
    vol_boost = 1.0 + np.clip(np.abs(returns) * 18.0, 0, 2.5)
    volume = (base_vol * vol_noise * vol_boost).astype(int)

    df = pd.DataFrame(
        {
            "Open": np.round(open_, 2),
            "High": np.round(high, 2),
            "Low": np.round(low, 2),
            "Close": np.round(close, 2),
            "Volume": volume,
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )
    return df.tail(days)


def build_sample_info(symbol: str) -> dict[str, Any]:
    prof = get_sample_profile(symbol)
    hist = build_sample_history(symbol, "1y")
    prev_close = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else prof["price"]
    last_close = float(hist["Close"].iloc[-1])
    high_52w = float(hist["High"].max())
    low_52w = float(hist["Low"].min())
    return {
        "symbol": prof["symbol"],
        "longName": prof["name"],
        "shortName": prof["name"],
        "sector": prof["sector"],
        "industry": prof["sector"],
        "currency": "TRY",
        "currentPrice": round(last_close, 2),
        "previousClose": round(prev_close, 2),
        "volume": int(hist["Volume"].iloc[-1]),
        "averageVolume": int(hist["Volume"].tail(20).mean()),
        "marketCap": prof["market_cap"],
        "fiftyTwoWeekHigh": round(high_52w, 2),
        "fiftyTwoWeekLow": round(low_52w, 2),
        "trailingPE": prof["pe"],
        "priceToBook": prof["pb"],
        "enterpriseToEbitda": prof["ev_ebitda"],
        "returnOnEquity": prof["roe"] / 100.0 if prof["roe"] is not None else None,
        "returnOnAssets": prof["roa"] / 100.0 if prof["roa"] is not None else None,
        "profitMargins": prof["net_margin"] / 100.0 if prof["net_margin"] is not None else None,
        "grossMargins": prof["gross_margin"] / 100.0 if prof["gross_margin"] is not None else None,
        "debtToEquity": prof["debt_to_equity"] * 100.0 if prof["debt_to_equity"] is not None else None,
        "currentRatio": prof["current_ratio"],
        "dividendYield": prof["dividend_yield"] / 100.0 if prof["dividend_yield"] is not None else None,
        "trailingEps": prof["eps"],
        "bookValue": prof["bvps"],
        "revenueGrowth": prof["revenue_growth"] / 100.0 if prof["revenue_growth"] is not None else None,
        "earningsGrowth": prof["earnings_growth"] / 100.0 if prof["earnings_growth"] is not None else None,
        "freeCashflow": prof["free_cashflow"],
        "beta": prof["beta"],
        "targetMeanPrice": prof["target_price"],
        "recommendationKey": prof["recommendation"],
        "numberOfAnalystOpinions": prof["analyst_count"],
        # Piotroski / Altman demo girdileri
        "_demo_prev_roa": (prof["roa"] - 0.8) / 100.0 if prof["roa"] is not None else None,
        "_demo_prev_leverage": (prof["debt_to_equity"] + 0.06) if prof["debt_to_equity"] is not None else None,
        "_demo_prev_current_ratio": (prof["current_ratio"] - 0.07) if prof["current_ratio"] is not None else None,
        "_demo_prev_gross_margin": (prof["gross_margin"] - 0.9) / 100.0 if prof["gross_margin"] is not None else None,
        "_demo_prev_asset_turnover": 0.72,
        "_demo_asset_turnover": 0.78,
        "_demo_shares_diluted": False,
        "_demo_net_income_positive": (prof["eps"] or 0) > 0,
        "_demo_ocf_positive": (prof["free_cashflow"] or 0) > 0,
        "_demo_accruals_good": (prof["free_cashflow"] or 0) >= 0,
        "_demo_altman_z": round(
            max(
                0.8,
                min(
                    5.8,
                    3.2
                    - (prof["debt_to_equity"] or 0.5) * 0.9
                    + ((prof["roa"] or 5.0) / 10.0)
                    + ((prof["current_ratio"] or 1.2) - 1.0) * 0.6,
                ),
            ),
            2,
        ),
    }


def build_sample_news(symbol: str) -> list[dict[str, Any]]:
    sym = normalize_symbol(symbol)
    meta = BIST100_CORE.get(sym, {"name": sym})
    now = datetime.now()
    return [
        {
            "title": f"[DEMO] {meta['name']} ({sym}) çeyreklik finansal sonuçlarını KAP'ta yayımladı",
            "date": (now - timedelta(days=2)).strftime("%Y-%m-%d"),
            "source": "KAP (Demo)",
        },
        {
            "title": f"[DEMO] {sym} için aracı kurum hedef fiyat ve rapor güncellemesi",
            "date": (now - timedelta(days=7)).strftime("%Y-%m-%d"),
            "source": "Araştırma (Demo)",
        },
        {
            "title": f"[DEMO] {meta['name']} yeni yatırım ve kapasite artış açıklaması",
            "date": (now - timedelta(days=14)).strftime("%Y-%m-%d"),
            "source": "KAP (Demo)",
        },
    ]


def build_sample_fund(code: str) -> dict[str, Any]:
    fc = code.strip().upper()
    name = POPULAR_FUNDS.get(fc, f"{fc} Yatırım Fonu")
    rng = np.random.default_rng(_seed_for(f"fund-{fc}"))
    return {
        "code": fc,
        "name": name,
        "price": round(float(rng.uniform(2.5, 48.0)), 4),
        "return_1m": round(float(rng.uniform(-2.0, 9.5)), 2),
        "return_3m": round(float(rng.uniform(3.0, 22.0)), 2),
        "return_6m": round(float(rng.uniform(8.0, 38.0)), 2),
        "return_1y": round(float(rng.uniform(22.0, 88.0)), 2),
        "sharpe_ratio": round(float(rng.uniform(0.6, 2.4)), 2),
        "volatility": round(float(rng.uniform(12.0, 34.0)), 2),
        "management_fee": round(float(rng.uniform(1.2, 3.2)), 2),
        "investors": int(rng.integers(5_000, 180_000)),
        "allocation": [
            {"asset": "Hisse Senedi", "weight": 78.5},
            {"asset": "Ters Repo / Nakit", "weight": 11.0},
            {"asset": "Yabancı Hisse", "weight": 6.5},
            {"asset": "Diğer", "weight": 4.0},
        ],
        "is_demo": True,
    }


def build_sample_macro() -> dict[str, Any]:
    return {
        "policy_rate": 42.50,
        "risk_free_rate": 32.80,
        "inflation_latest": {
            "tufe_yoy": 38.4,
            "tufe_mom": 2.45,
            "ufe_yoy": 27.6,
            "period": "Demo Özet",
        },
        "fx": [
            {"symbol": "USD/TRY", "price": 36.42, "change_pct": 0.18},
            {"symbol": "EUR/TRY", "price": 39.85, "change_pct": 0.31},
            {"symbol": "Gram Altın", "price": 3285.40, "change_pct": 0.72},
            {"symbol": "Ons Altın", "price": 2805.20, "change_pct": 0.54},
            {"symbol": "Brent Petrol", "price": 76.80, "change_pct": -0.45},
        ],
        "indices": [
            {"symbol": "XU100", "name": "BIST 100", "price": 10248.60, "change_pct": 1.14},
            {"symbol": "XU030", "name": "BIST 30", "price": 11420.15, "change_pct": 1.28},
            {"symbol": "XBANK", "name": "BIST Banka", "price": 15284.30, "change_pct": 1.92},
            {"symbol": "XUSIN", "name": "BIST Sınai", "price": 13412.80, "change_pct": 0.64},
        ],
        "crypto": [
            {"symbol": "BTCTRY", "price": 3_420_500, "change_pct": 1.85},
            {"symbol": "ETHTRY", "price": 118_450, "change_pct": 2.12},
        ],
        "calendar": [
            {"date": "Yaklaşan", "event": "TCMB PPK Faiz Kararı (Demo)", "importance": "Yüksek"},
            {"date": "Yaklaşan", "event": "TÜİK Aylık Enflasyon (TÜFE) (Demo)", "importance": "Yüksek"},
            {"date": "Yaklaşan", "event": "Sanayi Üretim Endeksi (Demo)", "importance": "Orta"},
        ],
        "is_demo": True,
    }
