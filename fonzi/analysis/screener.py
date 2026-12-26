"""Fonzi BIST Hisse Tarama ve Teknik Scanner Motoru."""

from __future__ import annotations

from typing import Any

from fonzi.analysis.master import analyze_stock
from fonzi.data.provider import MarketDataProvider
from fonzi.data.universe import BIST30_SYMBOLS, BIST100_CORE

SCREEN_PRESETS: dict[str, dict[str, Any]] = {
    "ustad_pick": {
        "label": "Üstadın Seçimi (Yüksek Bileşik Skor ≥ 65)",
        "min_composite": 65,
    },
    "value": {
        "label": "Değer Yatırımı (F/K ≤ 10, PD/DD ≤ 1.8, ROE ≥ 14)",
        "max_pe": 10.0,
        "max_pb": 1.8,
        "min_roe": 14.0,
    },
    "dividend": {
        "label": "Temettü Şampiyonları (Temettü ≥ %3)",
        "min_div_yield": 3.0,
    },
    "momentum": {
        "label": "Teknik Momentum Liderleri (Teknik Skor ≥ 65)",
        "min_tech": 65,
    },
    "oversold": {
        "label": "Aşırı Satım Tepki Adayları (RSI ≤ 38)",
        "max_rsi": 38.0,
    },
    "buffett": {
        "label": "Buffett Kalite Filtresi (Kalite ≥ 75, ROE ≥ 15)",
        "min_buffett": 75.0,
        "min_roe": 15.0,
    },
}


def screen_universe(
    index: str = "XU030",
    preset: str = "ustad_pick",
    limit: int = 18,
    offline: bool | None = None,
    min_score: float | None = None,
    max_pe: float | None = None,
    min_roe: float | None = None,
    max_rsi: float | None = None,
    sector: str | None = None,
) -> list[dict[str, Any]]:
    """Seçili BIST endeksindeki hisseleri Fonzi skorları ve filtrelerle tarar."""
    prov = MarketDataProvider(offline=offline)
    idx = index.upper()
    if idx == "XU030":
        symbols = list(BIST30_SYMBOLS)[:limit]
    else:
        symbols = list(BIST100_CORE.keys())[:limit]

    rules = dict(SCREEN_PRESETS.get(preset, {}))
    if min_score is not None:
        rules["min_composite"] = min_score
    if max_pe is not None:
        rules["max_pe"] = max_pe
    if min_roe is not None:
        rules["min_roe"] = min_roe
    if max_rsi is not None:
        rules["max_rsi"] = max_rsi

    rows: list[dict[str, Any]] = []
    for sym in symbols:
        try:
            rep = analyze_stock(sym, period="6mo", offline=offline, provider=prov)
        except Exception:
            continue
        r = rep.fundamental.ratios
        ind = rep.technical.indicators
        pe = r.get("F/K (P/E)")
        pb = r.get("PD/DD (P/B)")
        roe = r.get("ROE (%)")
        div_y = r.get("Temettü Verimi (%)")
        rsi = ind.get("RSI14")

        if sector and sector.lower() not in rep.snapshot.sector.lower():
            continue
        if "min_composite" in rules and rep.composite_score < rules["min_composite"]:
            continue
        if "min_tech" in rules and rep.technical.score < rules["min_tech"]:
            continue
        if "max_pe" in rules and (pe is None or pe <= 0 or pe > rules["max_pe"]):
            continue
        if "max_pb" in rules and (pb is None or pb <= 0 or pb > rules["max_pb"]):
            continue
        if "min_roe" in rules and (roe is None or roe < rules["min_roe"]):
            continue
        if "min_div_yield" in rules and (div_y is None or div_y < rules["min_div_yield"]):
            continue
        if "max_rsi" in rules and (not isinstance(rsi, (int, float)) or rsi > rules["max_rsi"]):
            continue
        if "min_buffett" in rules and ((rep.fundamental.buffett_score or 0) < rules["min_buffett"]):
            continue

        rows.append(
            {
                "symbol": sym,
                "name": rep.snapshot.name,
                "sector": rep.snapshot.sector,
                "price": rep.snapshot.price,
                "change_pct": rep.snapshot.change_pct,
                "composite_score": rep.composite_score,
                "tech_score": rep.technical.score,
                "fund_score": rep.fundamental.score,
                "verdict": rep.verdict,
                "grade": rep.fundamental.quality_grade,
                "pe": pe,
                "pb": pb,
                "roe": roe,
                "div_yield": div_y,
                "rsi": rsi,
                "upside_pct": rep.fundamental.consensus_upside_pct,
                "is_demo": rep.is_demo,
            }
        )

    rows.sort(key=lambda x: x["composite_score"], reverse=True)
    return rows


def scan_condition(
    condition: str,
    index: str = "XU030",
    limit: int = 18,
    offline: bool | None = None,
) -> list[dict[str, Any]]:
    """Basit güvenli koşul ifadesi ile teknik/temel tarama yapar.

    Örnek: "rsi < 45 and tech_score > 55" veya "pe < 10 and roe > 15"
    Desteklenen alanlar: price, rsi, adx, tech_score, fund_score, composite_score, pe, pb, roe, div_yield
    """
    all_rows = screen_universe(index=index, preset="", limit=limit, offline=offline)
    cond = condition.strip().lower()
    if not cond:
        return all_rows

    allowed_ops = {"<", "<=", ">", ">=", "==", "!=", "and", "or", "(", ")"}
    import ast

    try:
        tree = ast.parse(cond, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Geçersiz tarama koşulu: {exc}") from exc

    allowed_nodes = (
        ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.Compare, ast.Name, ast.Load,
        ast.Constant, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
        ast.UnaryOp, ast.USub, ast.UAdd,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError(f"Güvenlik nedeniyle desteklenmeyen ifade: {type(node).__name__}")
    _ = allowed_ops

    matched: list[dict[str, Any]] = []
    for row in all_rows:
        env = {
            "price": row["price"],
            "rsi": row["rsi"],
            "tech_score": row["tech_score"],
            "fund_score": row["fund_score"],
            "composite_score": row["composite_score"],
            "score": row["composite_score"],
            "pe": row["pe"],
            "fk": row["pe"],
            "pb": row["pb"],
            "pddd": row["pb"],
            "roe": row["roe"],
            "div_yield": row["div_yield"],
            "temettu": row["div_yield"],
        }
        try:
            # Eksik (None) alan varsa karşılaştırmayıFalse kabul et
            used_names = [n.id for n in ast.walk(tree) if isinstance(n, ast.Name)]
            if any(env.get(name) is None for name in used_names):
                continue
            if eval(compile(tree, "<fonzi-scan>", "eval"), {"__builtins__": {}}, env):
                matched.append(row)
        except Exception:
            continue
    return matched
