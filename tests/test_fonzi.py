"""Fonzi temel analiz, teknik analiz, backtest ve API birim testleri."""

from __future__ import annotations

from pathlib import Path

from starlette.testclient import TestClient

from fonzi.analysis.backtest import STRATEGIES, run_backtest
from fonzi.analysis.fundamental import analyze_fundamental
from fonzi.analysis.master import analyze_stock
from fonzi.analysis.screener import scan_condition, screen_universe
from fonzi.analysis.technical import analyze_technical
from fonzi.api.server import create_app
from fonzi.charts import make_chart
from fonzi.data.sample_data import build_sample_history, build_sample_info


def test_technical_report_fields() -> None:
    df = build_sample_history("THYAO", "1y")
    rep = analyze_technical("THYAO", df, is_demo=True)
    assert 0 <= rep.score <= 100
    assert rep.pivots is not None
    assert rep.trade_plan is not None
    assert rep.trade_plan.stop_loss < rep.last_price < rep.trade_plan.target_1


def test_fundamental_report_models() -> None:
    info = build_sample_info("GARAN")
    rep = analyze_fundamental("GARAN", info, price=info["currentPrice"], is_demo=True)
    assert 0 <= rep.score <= 100
    assert rep.piotroski_score is not None
    assert rep.buffett_score is not None
    assert len(rep.valuations) >= 2


def test_master_ranks_strong_over_weak() -> None:
    strong = analyze_stock("GARAN", period="1y", offline=True)
    weak = analyze_stock("HEKTS", period="1y", offline=True)
    assert strong.composite_score > weak.composite_score


def test_backtest_all_strategies() -> None:
    for s in STRATEGIES:
        res = run_backtest("THYAO", strategy=s, period="1y", offline=True)
        assert res.final_capital > 0


def test_screener_and_scan_security() -> None:
    rows = screen_universe(index="XU030", preset="value", limit=10, offline=True)
    assert len(rows) > 0
    matched = scan_condition("pe < 12 and roe > 10", index="XU030", limit=10, offline=True)
    assert all(r["pe"] < 12 and r["roe"] > 10 for r in matched)


def test_api_endpoints() -> None:
    client = TestClient(create_app(offline=True))
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/analyze/THYAO").status_code == 200
    assert client.get("/api/backtest/THYAO?strategy=supertrend_follow").status_code == 200
    assert client.get("/api/fund/AAK").status_code == 200
    assert client.get("/api/macro").status_code == 200
    r_chart = client.get("/api/chart/THYAO?period=6mo")
    assert r_chart.status_code == 200
    assert r_chart.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_png_chart_generation(tmp_path: Path) -> None:
    res = make_chart("GARAN", period="6mo", offline=True, output_dir=tmp_path)
    out = Path(res["path"])
    assert out.exists()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert res["ok"] is True and res["bars"] > 20
