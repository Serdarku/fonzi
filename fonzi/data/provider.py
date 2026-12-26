"""Birleşik piyasa veri sağlayıcısı.

Öncelik sırası:
1. borsapy 0.11.0 (BIST hisseleri, TEFAS, FX, Kripto, TCMB, Enflasyon, Ekonomik Takvim)
2. yfinance fallback (`.IS` uzantısı ile OHLCV ve temel bilgiler)
3. Deterministik demo fallback (ağ yoksa veya `--offline` seçiliyse; açıkça `is_demo=True`)
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import pandas as pd

from fonzi.cache import cache
from fonzi.config import settings
from fonzi.data.sample_data import (
    build_sample_fund,
    build_sample_history,
    build_sample_info,
    build_sample_macro,
    build_sample_news,
)
from fonzi.data.universe import BIST30_SYMBOLS, BIST100_CORE, get_symbol_meta, normalize_symbol
from fonzi.models import DataSourceType, MacroSnapshot, StockSnapshot

logger = logging.getLogger("fonzi.provider")


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if pd.isna(f) or f in (float("inf"), float("-inf")):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """OHLCV DataFrame sütunlarını standart [Open, High, Low, Close, Volume] haline getirir."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(c[0]) for c in out.columns]
    col_map = {str(c).strip().lower(): str(c) for c in out.columns}
    rename: dict[str, str] = {}
    for target in ("Open", "High", "Low", "Close", "Volume"):
        key = target.lower()
        if key in col_map:
            rename[col_map[key]] = target
    out = out.rename(columns=rename)
    required = ["Open", "High", "Low", "Close"]
    if not all(col in out.columns for col in required):
        return pd.DataFrame()
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    out = out[["Open", "High", "Low", "Close", "Volume"]].copy()
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    return out


class MarketDataProvider:
    """BIST, TEFAS ve makro veri sağlayıcı cephesi."""

    def __init__(self, offline: bool | None = None, use_cache: bool = True) -> None:
        self._offline_override = offline
        self.use_cache = use_cache
        self._bp = None
        self._evds_configured = False

    @property
    def offline(self) -> bool:
        return settings.offline if self._offline_override is None else self._offline_override

    def _get_bp(self):
        if self._bp is None:
            import borsapy as bp

            self._bp = bp
        if settings.evds_api_key and not self._evds_configured:
            try:
                self._bp.set_evds_key(settings.evds_api_key)
                self._evds_configured = True
            except Exception:
                pass
        return self._bp

    def get_history(
        self, symbol: str, period: str = "1y", interval: str = "1d"
    ) -> tuple[pd.DataFrame, DataSourceType]:
        sym = normalize_symbol(symbol)
        cache_key = f"hist_{sym}_{period}_{interval}"

        if self.offline:
            return build_sample_history(sym, period), "demo"

        if self.use_cache:
            cached = cache.get(cache_key)
            if cached and isinstance(cached, dict) and cached.get("rows"):
                df = pd.DataFrame(cached["rows"])
                df.index = pd.to_datetime(cached["index"])
                df.index.name = "Date"
                return _normalize_ohlcv(df), cached.get("source", "borsapy")

        # 1) borsapy
        try:
            bp = self._get_bp()
            ticker = bp.Ticker(sym)
            df = _normalize_ohlcv(ticker.history(period=period, interval=interval))
            if len(df) >= 20:
                if self.use_cache:
                    cache.set(
                        cache_key,
                        {
                            "source": "borsapy",
                            "index": [str(i) for i in df.index],
                            "rows": df.to_dict(orient="records"),
                        },
                    )
                return df, "borsapy"
        except Exception as exc:
            logger.debug("borsapy history fallback %s: %s", sym, exc)

        # 2) yfinance
        try:
            import yfinance as yf

            yf_period = {"1ay": "1mo", "3ay": "3mo", "6ay": "6mo"}.get(period, period)
            yf_df = yf.Ticker(f"{sym}.IS").history(period=yf_period, interval=interval)
            df = _normalize_ohlcv(yf_df)
            if len(df) >= 20:
                if self.use_cache:
                    cache.set(
                        cache_key,
                        {
                            "source": "yfinance",
                            "index": [str(i) for i in df.index],
                            "rows": df.to_dict(orient="records"),
                        },
                    )
                return df, "yfinance"
        except Exception as exc:
            logger.debug("yfinance history fallback %s: %s", sym, exc)

        # 3) Demo fallback
        return build_sample_history(sym, period), "demo"

    def get_info(self, symbol: str) -> tuple[dict[str, Any], DataSourceType]:
        sym = normalize_symbol(symbol)
        cache_key = f"info_{sym}"

        if self.offline:
            return build_sample_info(sym), "demo"

        if self.use_cache:
            cached = cache.get(cache_key)
            if cached and isinstance(cached, dict) and cached.get("info"):
                return cached["info"], cached.get("source", "borsapy")

        # 1) borsapy
        try:
            bp = self._get_bp()
            ticker = bp.Ticker(sym)
            info = ticker.info
            if isinstance(info, dict) and len(info) > 3:
                if self.use_cache:
                    cache.set(cache_key, {"source": "borsapy", "info": info})
                return info, "borsapy"
        except Exception as exc:
            logger.debug("borsapy info fallback %s: %s", sym, exc)

        # 2) yfinance
        try:
            import yfinance as yf

            info = yf.Ticker(f"{sym}.IS").info
            if isinstance(info, dict) and len(info) > 3:
                if self.use_cache:
                    cache.set(cache_key, {"source": "yfinance", "info": info})
                return info, "yfinance"
        except Exception as exc:
            logger.debug("yfinance info fallback %s: %s", sym, exc)

        return build_sample_info(sym), "demo"

    def get_financials(self, symbol: str) -> dict[str, pd.DataFrame]:
        """Bilanço, gelir tablosu ve nakit akışını döndürür (canlı modda)."""
        sym = normalize_symbol(symbol)
        out: dict[str, pd.DataFrame] = {}
        if self.offline:
            return out
        try:
            bp = self._get_bp()
            ticker = bp.Ticker(sym)
            for name, attr in (
                ("balance_sheet", "balance_sheet"),
                ("income_stmt", "income_stmt"),
                ("cashflow", "cashflow"),
            ):
                try:
                    df = getattr(ticker, attr)
                    if isinstance(df, pd.DataFrame) and not df.empty:
                        out[name] = df
                except Exception:
                    continue
        except Exception as exc:
            logger.debug("financials unavailable %s: %s", sym, exc)
        return out

    def get_news(self, symbol: str, limit: int = 8) -> tuple[list[dict[str, Any]], DataSourceType]:
        sym = normalize_symbol(symbol)
        if self.offline:
            return build_sample_news(sym)[:limit], "demo"
        try:
            bp = self._get_bp()
            raw = bp.Ticker(sym).news
            items: list[dict[str, Any]] = []
            if isinstance(raw, pd.DataFrame) and not raw.empty:
                for _, row in raw.head(limit).iterrows():
                    items.append(
                        {
                            "title": str(row.get("Title") or row.get("title") or row.get("Headline") or ""),
                            "date": str(row.get("Date") or row.get("date") or ""),
                            "source": str(row.get("Source") or row.get("source") or "KAP"),
                        }
                    )
            elif isinstance(raw, list):
                for entry in raw[:limit]:
                    if isinstance(entry, dict):
                        items.append(
                            {
                                "title": str(entry.get("title") or entry.get("Title") or ""),
                                "date": str(entry.get("date") or entry.get("Date") or ""),
                                "source": str(entry.get("source") or entry.get("Source") or "KAP"),
                            }
                        )
            if items:
                return items, "borsapy"
        except Exception as exc:
            logger.debug("news fallback %s: %s", sym, exc)
        return build_sample_news(sym)[:limit], "demo"

    def get_analyst_data(self, symbol: str, info: dict[str, Any] | None = None) -> dict[str, Any]:
        sym = normalize_symbol(symbol)
        info = info or {}
        target = _safe_float(info.get("targetMeanPrice") or info.get("target_price"))
        price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice") or info.get("price"))
        upside = None
        if target and price and price > 0:
            upside = round(((target - price) / price) * 100.0, 2)

        result: dict[str, Any] = {
            "recommendation": str(info.get("recommendationKey") or info.get("recommendation") or "bilinmiyor"),
            "target_mean_price": target,
            "target_high_price": _safe_float(info.get("targetHighPrice")),
            "target_low_price": _safe_float(info.get("targetLowPrice")),
            "analyst_count": info.get("numberOfAnalystOpinions") or info.get("analyst_count"),
            "upside_pct": upside,
        }
        if not self.offline:
            try:
                bp = self._get_bp()
                apt = bp.Ticker(sym).analyst_price_targets
                if isinstance(apt, dict):
                    result["target_mean_price"] = result["target_mean_price"] or _safe_float(
                        apt.get("mean") or apt.get("targetMean")
                    )
                    result["target_high_price"] = result["target_high_price"] or _safe_float(apt.get("high"))
                    result["target_low_price"] = result["target_low_price"] or _safe_float(apt.get("low"))
                    if result["target_mean_price"] and price and price > 0:
                        result["upside_pct"] = round(
                            ((result["target_mean_price"] - price) / price) * 100.0, 2
                        )
            except Exception:
                pass
        return result

    def build_snapshot(
        self, symbol: str, hist: pd.DataFrame, info: dict[str, Any], source: DataSourceType
    ) -> StockSnapshot:
        sym = normalize_symbol(symbol)
        meta = get_symbol_meta(sym)
        last_close = float(hist["Close"].iloc[-1]) if not hist.empty else (_safe_float(info.get("currentPrice")) or 0.0)
        prev_close = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else _safe_float(info.get("previousClose"))
        change_pct = None
        if prev_close and prev_close > 0:
            change_pct = round(((last_close - prev_close) / prev_close) * 100.0, 2)

        vol = float(hist["Volume"].iloc[-1]) if not hist.empty and "Volume" in hist.columns else _safe_float(info.get("volume"))
        avg_vol = (
            float(hist["Volume"].tail(20).mean())
            if len(hist) >= 5 and "Volume" in hist.columns
            else _safe_float(info.get("averageVolume"))
        )
        high_52w = _safe_float(info.get("fiftyTwoWeekHigh")) or (float(hist["High"].tail(252).max()) if not hist.empty else None)
        low_52w = _safe_float(info.get("fiftyTwoWeekLow")) or (float(hist["Low"].tail(252).min()) if not hist.empty else None)

        return StockSnapshot(
            symbol=sym,
            name=str(info.get("longName") or info.get("shortName") or meta["name"]),
            sector=str(info.get("sector") or meta["sector"]),
            industry=str(info.get("industry") or ""),
            currency=str(info.get("currency") or "TRY"),
            price=round(last_close, 2),
            prev_close=round(prev_close, 2) if prev_close is not None else None,
            change_pct=change_pct,
            volume=round(vol, 0) if vol is not None else None,
            avg_volume=round(avg_vol, 0) if avg_vol is not None else None,
            market_cap=_safe_float(info.get("marketCap")),
            high_52w=round(high_52w, 2) if high_52w is not None else None,
            low_52w=round(low_52w, 2) if low_52w is not None else None,
            beta=_safe_float(info.get("beta")),
            source=source,
            is_demo=(source == "demo"),
            updated_at=datetime.now().isoformat(timespec="seconds"),
        )

    def get_index_symbols(self, index_name: str = "XU100") -> list[str]:
        idx = index_name.strip().upper()
        if idx == "XU030":
            fallback = list(BIST30_SYMBOLS)
        else:
            fallback = list(BIST100_CORE.keys())
        if self.offline:
            return fallback
        try:
            bp = self._get_bp()
            syms = bp.Index(idx).component_symbols
            if syms:
                return [normalize_symbol(s) for s in syms]
        except Exception:
            pass
        return fallback

    def get_fund(self, code: str) -> dict[str, Any]:
        fc = code.strip().upper()
        if self.offline:
            return build_sample_fund(fc)
        try:
            bp = self._get_bp()
            fund = bp.Fund(fc)
            info = fund.info if isinstance(fund.info, dict) else {}
            perf = {}
            try:
                p = fund.performance
                perf = p if isinstance(p, dict) else {}
            except Exception:
                pass
            risk = {}
            try:
                r = fund.risk_metrics
                risk = r if isinstance(r, dict) else {}
            except Exception:
                pass
            alloc: list[dict[str, Any]] = []
            try:
                a = fund.allocation
                if isinstance(a, pd.DataFrame) and not a.empty:
                    for _, row in a.iterrows():
                        alloc.append({str(k): v for k, v in row.to_dict().items()})
                elif isinstance(a, list):
                    alloc = a
            except Exception:
                pass
            if info:
                return {
                    "code": fc,
                    "name": info.get("name") or info.get("title") or fc,
                    "price": _safe_float(info.get("price")),
                    "return_1m": _safe_float(perf.get("1m") or info.get("return_1m")),
                    "return_3m": _safe_float(perf.get("3m") or info.get("return_3m")),
                    "return_6m": _safe_float(perf.get("6m") or info.get("return_6m")),
                    "return_1y": _safe_float(perf.get("1y") or info.get("return_1y")),
                    "sharpe_ratio": _safe_float(risk.get("sharpe") or getattr(fund, "sharpe_ratio", None)),
                    "volatility": _safe_float(risk.get("volatility")),
                    "management_fee": _safe_float(getattr(fund, "management_fee", None)),
                    "investors": info.get("investors"),
                    "allocation": alloc,
                    "is_demo": False,
                }
        except Exception as exc:
            logger.debug("fund fallback %s: %s", fc, exc)
        return build_sample_fund(fc)

    def get_macro(self) -> MacroSnapshot:
        if self.offline:
            return MacroSnapshot(**build_sample_macro())

        cache_key = "macro_snapshot"
        if self.use_cache:
            cached = cache.get(cache_key, ttl=600)
            if cached and isinstance(cached, dict):
                return MacroSnapshot(**cached)

        data: dict[str, Any] = {
            "policy_rate": None,
            "risk_free_rate": None,
            "inflation_latest": {},
            "fx": [],
            "indices": [],
            "crypto": [],
            "calendar": [],
            "is_demo": False,
        }
        live_hits = 0
        try:
            bp = self._get_bp()
            try:
                data["policy_rate"] = _safe_float(bp.policy_rate())
                if data["policy_rate"] is not None:
                    live_hits += 1
            except Exception:
                pass
            try:
                data["risk_free_rate"] = _safe_float(bp.risk_free_rate())
                if data["risk_free_rate"] is not None:
                    live_hits += 1
            except Exception:
                pass
            try:
                inf = bp.Inflation().latest()
                if isinstance(inf, dict):
                    data["inflation_latest"] = inf
                    live_hits += 1
            except Exception:
                pass
            for fx_code, label in (("USD", "USD/TRY"), ("EUR", "EUR/TRY"), ("gram-altin", "Gram Altın")):
                try:
                    cur = bp.FX(fx_code).current
                    if isinstance(cur, dict):
                        data["fx"].append(
                            {
                                "symbol": label,
                                "price": _safe_float(cur.get("last") or cur.get("price") or cur.get("close")),
                                "change_pct": _safe_float(cur.get("change_percent") or cur.get("change_pct")),
                            }
                        )
                        live_hits += 1
                except Exception:
                    continue
            for idx_code, label in (("XU100", "BIST 100"), ("XU030", "BIST 30"), ("XBANK", "BIST Banka")):
                try:
                    info = bp.Index(idx_code).info
                    if isinstance(info, dict):
                        data["indices"].append(
                            {
                                "symbol": idx_code,
                                "name": label,
                                "price": _safe_float(info.get("last") or info.get("price")),
                                "change_pct": _safe_float(info.get("change_percent") or info.get("change_pct")),
                            }
                        )
                        live_hits += 1
                except Exception:
                    continue
            try:
                btc = bp.Crypto("BTCTRY").current
                if isinstance(btc, dict):
                    data["crypto"].append(
                        {
                            "symbol": "BTCTRY",
                            "price": _safe_float(btc.get("last") or btc.get("price")),
                            "change_pct": _safe_float(btc.get("change_percent") or btc.get("change_pct")),
                        }
                    )
                    live_hits += 1
            except Exception:
                pass
        except Exception as exc:
            logger.debug("macro live fetch failed: %s", exc)

        if live_hits == 0:
            return MacroSnapshot(**build_sample_macro())

        snap = MacroSnapshot(**data)
        if self.use_cache:
            cache.set(cache_key, snap.model_dump())
        return snap

    def search(self, query: str) -> list[dict[str, str]]:
        q = query.strip().upper()
        results: list[dict[str, str]] = []
        if not self.offline:
            try:
                bp = self._get_bp()
                found = bp.search(query)
                if isinstance(found, list):
                    for item in found[:15]:
                        if isinstance(item, dict):
                            results.append(
                                {
                                    "symbol": str(item.get("symbol") or ""),
                                    "name": str(item.get("name") or item.get("description") or ""),
                                    "type": str(item.get("type") or "BIST"),
                                }
                            )
                if results:
                    return results
            except Exception:
                pass
        for sym, meta in BIST100_CORE.items():
            if q in sym or q in meta["name"].upper() or q in meta["sector"].upper():
                results.append({"symbol": sym, "name": meta["name"], "type": meta["sector"]})
        return results[:15]
