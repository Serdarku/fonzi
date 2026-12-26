"""Fonzi uçtan uca hızlı doğrulama scripti (unittest/pytest gerektirmeden çalışır)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Windows cp1254/cp1252 terminallerinde Türkçe çıktıyı koru
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from starlette.testclient import TestClient

from fonzi.analysis.backtest import STRATEGIES, run_backtest
from fonzi.analysis.fundamental import analyze_fundamental
from fonzi.analysis.master import analyze_stock
from fonzi.analysis.portfolio import PortfolioStore
from fonzi.analysis.screener import scan_condition, screen_universe
from fonzi.analysis.technical import analyze_technical
from fonzi.api.server import create_app
from fonzi.charts import make_chart
from fonzi.data.sample_data import build_sample_history, build_sample_info
from fonzi.mcp_server import create_mcp_server


def main() -> None:
    print("1/8 Teknik analiz testi...")
    df = build_sample_history("THYAO", "1y")
    tech = analyze_technical("THYAO", df, is_demo=True)
    assert 0 <= tech.score <= 100
    assert len(tech.votes) >= 8
    assert tech.pivots is not None
    assert tech.trade_plan is not None
    assert tech.trade_plan.stop_loss < tech.last_price < tech.trade_plan.target_1
    assert len(tech.series["close"]) > 50
    print(f"    OK: THYAO Teknik={tech.score}/100 ({tech.signal}), {len(tech.votes)} oy")

    print("2/8 Temel analiz & değerleme testi...")
    info = build_sample_info("THYAO")
    fund = analyze_fundamental("THYAO", info, price=tech.last_price, is_demo=True)
    assert 0 <= fund.score <= 100
    assert fund.piotroski_score is not None and 0 <= fund.piotroski_score <= 9
    assert fund.buffett_score is not None
    assert len(fund.valuations) >= 2
    assert fund.consensus_fair_value is not None
    print(f"    OK: THYAO Temel={fund.score}/100 ({fund.quality_grade}), Piotroski={fund.piotroski_score}/9, İçsel={fund.consensus_fair_value} TL")

    print("3/8 Borsa Üstadı birleşik rapor testi...")
    rep = analyze_stock("GARAN", period="1y", offline=True)
    rep_weak = analyze_stock("HEKTS", period="1y", offline=True)
    assert 0 <= rep.composite_score <= 100
    assert rep.composite_score > rep_weak.composite_score
    assert rep.is_demo is True
    assert "YASAL UYARI" in rep.disclaimer
    print(f"    OK: GARAN={rep.composite_score} ({rep.verdict}) > HEKTS={rep_weak.composite_score} ({rep_weak.verdict})")

    print("4/8 Backtest motoru (5 strateji) testi...")
    for strat in STRATEGIES:
        bt = run_backtest("THYAO", strategy=strat, period="1y", capital=100_000, offline=True)
        assert bt.final_capital > 0
        assert bt.max_drawdown_pct <= 0
        assert len(bt.equity_curve) > 10
    print(f"    OK: {len(STRATEGIES)} strateji doğrulandı")

    print("5/8 Tarayıcı ve özel koşul scanner testi...")
    picks = screen_universe(index="XU030", preset="value", limit=12, offline=True)
    scanned = scan_condition("pe < 12 and roe > 12", index="XU030", limit=12, offline=True)
    assert isinstance(picks, list) and len(picks) > 0
    assert all(r["pe"] < 12 and r["roe"] > 12 for r in scanned)
    print(f"    OK: value={len(picks)} hisse, scan={len(scanned)} hisse")

    print("6/8 Portföy SQLite testi...")
    with tempfile.TemporaryDirectory() as tmp:
        store = PortfolioStore(Path(tmp) / "test.db")
        store.add_position("THYAO", 10, 280.0, "uzun vade")
        store.add_position("GARAN", 20, 120.0, "banka")
        summary = store.summary(offline=True)
        assert len(summary["positions"]) == 2
        assert summary["total_value"] > 0
        assert store.remove_position("GARAN") is True
    print("    OK: Portföy ekleme/hesaplama/silme doğrulandı")

    print("7/8 Starlette API uç noktaları ve MCP sunucusu testi...")
    client = TestClient(create_app(offline=True))
    assert client.get("/").status_code == 200
    assert "FONZİ" in client.get("/").text
    assert client.get("/api/health").json()["status"] == "ok"
    r_an = client.get("/api/analyze/THYAO?period=6mo")
    assert r_an.status_code == 200 and r_an.json()["symbol"] == "THYAO"
    assert client.get("/api/screen?preset=ustad_pick&limit=8").status_code == 200
    assert client.get("/api/scan?condition=rsi%20%3E%200&limit=8").status_code == 200
    assert client.get("/api/backtest/THYAO?strategy=macd_cross").status_code == 200
    assert client.get("/api/fund/AAK").json()["code"] == "AAK"
    assert client.get("/api/macro").json()["policy_rate"] is not None
    assert client.get("/api/search?q=THY").json()["results"][0]["symbol"] == "THYAO"

    # MCP sunucu kurulum & araç kaydı testi
    mcp_srv = create_mcp_server(offline=True)
    assert mcp_srv.name == "fonzi"
    sample_json = json.dumps(r_an.json()["verdict"], ensure_ascii=False)
    print(f"    OK: API 9/9 ve MCP sunucusu doğrulandı (THYAO={sample_json})")

    print("8/8 PNG grafik üretimi ve API chart uç noktası testi...")
    with tempfile.TemporaryDirectory() as tmp:
        chart = make_chart("THYAO", period="1y", offline=True, output_dir=tmp)
        chart_file = Path(chart["path"])
        assert chart_file.exists() and chart_file.stat().st_size > 20_000
        assert chart_file.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert chart["technical_score"] > 0
    r_chart = client.get("/api/chart/THYAO?period=6mo")
    assert r_chart.status_code == 200
    assert r_chart.headers["content-type"] == "image/png"
    assert r_chart.content[:8] == b"\x89PNG\r\n\x1a\n"
    print("    OK: PNG grafik ve /api/chart doğrulandı")

    print("\nTUM TESTLER BASARIYLA GECTI!")


if __name__ == "__main__":
    main()
