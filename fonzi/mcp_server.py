"""Fonzi MCP Sunucusu (saidsurucu/borsa-mcp mimarisinden esinlenilmiştir).

Yapay zeka asistanlarına salt-okunur (read-only) BIST analiz araçları sunar.
Çalıştırmak için: `fonzi mcp` veya `python -m fonzi mcp`
"""

from __future__ import annotations

import json
from typing import Any

from mcp.server import MCPServer

from fonzi.analysis.backtest import STRATEGIES, run_backtest
from fonzi.analysis.master import analyze_stock
from fonzi.analysis.screener import SCREEN_PRESETS, scan_condition, screen_universe
from fonzi.charts import make_chart
from fonzi.data.provider import MarketDataProvider


def _dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


def create_mcp_server(offline: bool | None = None) -> MCPServer:
    """Fonzi read-only MCP sunucusunu oluşturur."""
    mcp = MCPServer("fonzi")
    prov = MarketDataProvider(offline=offline)

    @mcp.tool(description="BIST hissesi için tam kapsamlı Teknik + Temel + Borsa Üstadı raporu üretir.")
    def get_ustad_report(symbol: str, period: str = "1y") -> str:
        rep = analyze_stock(symbol, period=period, offline=offline, provider=prov)
        data = rep.model_dump()
        # LLM bağlamını şişirmemek için grafik dizilerini çıkar
        if "technical" in data and "series" in data["technical"]:
            data["technical"].pop("series", None)
        return _dumps(data)

    @mcp.tool(description="BIST hissesi teknik analiz göstergeleri, pivot ve işlem planı döndürür.")
    def get_technical_analysis(symbol: str, period: str = "1y") -> str:
        rep = analyze_stock(symbol, period=period, offline=offline, provider=prov)
        tech = rep.technical.model_dump()
        tech.pop("series", None)
        return _dumps(tech)

    @mcp.tool(description="BIST hissesi temel analiz rasyoları, Piotroski, Altman Z, Buffett ve değerleme modellerini döndürür.")
    def get_fundamental_analysis(symbol: str) -> str:
        rep = analyze_stock(symbol, period="6mo", offline=offline, provider=prov)
        return _dumps(rep.fundamental.model_dump())

    @mcp.tool(description="BIST sembol, şirket adı veya sektör araması yapar.")
    def search_symbol(query: str) -> str:
        return _dumps(prov.search(query))

    @mcp.tool(description="BIST hisselerini hazır şablonlarla tarar (ustad_pick, value, dividend, momentum, oversold, buffett).")
    def screen_bist(preset: str = "ustad_pick", index: str = "XU030", limit: int = 15) -> str:
        rows = screen_universe(index=index, preset=preset, limit=limit, offline=offline)
        return _dumps({"preset": preset, "available_presets": list(SCREEN_PRESETS.keys()), "results": rows})

    @mcp.tool(description="Koşul ifadesiyle teknik/temel tarama yapar (ör: 'rsi < 45 and pe < 12').")
    def scan_stocks(condition: str, index: str = "XU030", limit: int = 15) -> str:
        rows = scan_condition(condition=condition, index=index, limit=limit, offline=offline)
        return _dumps({"condition": condition, "results": rows})

    @mcp.tool(description="Bir BIST hissesi üzerinde hazır stratejilerle backtest çalıştırır.")
    def backtest_strategy(
        symbol: str,
        strategy: str = "supertrend_follow",
        period: str = "1y",
        capital: float = 100000.0,
    ) -> str:
        res = run_backtest(
            symbol=symbol,
            strategy=strategy,
            period=period,
            capital=capital,
            offline=offline,
            provider=prov,
        )
        data = res.model_dump()
        data.pop("equity_curve", None)
        data["available_strategies"] = STRATEGIES
        return _dumps(data)

    @mcp.tool(description="BIST hissesi için mum, SMA/Bollinger/SuperTrend, hacim, RSI ve MACD içeren PNG grafik üretir ve dosya yolunu döndürür.")
    def chart(symbol: str, period: str = "1y", show_plan: bool = True) -> str:
        return _dumps(make_chart(symbol, period=period, offline=offline, provider=prov, show_plan=show_plan))

    @mcp.tool(description="TEFAS yatırım fonu bilgisi, getiri, Sharpe ve varlık dağılımını döndürür.")
    def get_tefas_fund(fund_code: str) -> str:
        return _dumps(prov.get_fund(fund_code))

    @mcp.tool(description="TCMB politika faizi, enflasyon, döviz, altın, BIST endeksleri ve kripto özetini döndürür.")
    def get_macro_snapshot() -> str:
        return _dumps(prov.get_macro().model_dump())

    @mcp.tool(description="Bir BIST hissesi için son haber ve KAP bildirimlerini döndürür.")
    def get_stock_news(symbol: str, limit: int = 6) -> str:
        news, src = prov.get_news(symbol, limit=limit)
        return _dumps({"symbol": symbol.upper(), "source": src, "news": news})

    return mcp


def run_mcp_server(offline: bool | None = None) -> None:
    server = create_mcp_server(offline=offline)
    server.run(transport="stdio")
