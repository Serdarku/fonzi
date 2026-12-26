"""Fonzi ASGI REST API ve Borsa Üstadı Web Terminali (Starlette + Uvicorn)."""

from __future__ import annotations

from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Route

from fonzi import DISCLAIMER, __version__
from fonzi.analysis.backtest import STRATEGIES, run_backtest
from fonzi.analysis.master import analyze_stock
from fonzi.analysis.portfolio import PortfolioStore
from fonzi.analysis.screener import SCREEN_PRESETS, scan_condition, screen_universe
from fonzi.cache import cache
from fonzi.charts import make_chart
from fonzi.data.provider import MarketDataProvider
from fonzi.data.universe import BIST30_SYMBOLS, BIST100_CORE, POPULAR_FUNDS

WEB_INDEX = Path(__file__).resolve().parent.parent / "web" / "index.html"


def _parse_bool(val: str | None) -> bool | None:
    if val is None:
        return None
    low = val.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return None


def _parse_float(val: str | None) -> float | None:
    if val is None or val.strip() == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _parse_int(val: str | None, default: int, lo: int = 1, hi: int = 50) -> int:
    try:
        num = int(val) if val is not None else default
    except ValueError:
        num = default
    return max(lo, min(hi, num))


def create_app(offline: bool | None = None) -> Starlette:
    """Starlette ASGI uygulama fabrikası."""

    def _offline(request: Request) -> bool | None:
        param = _parse_bool(request.query_params.get("offline"))
        return offline if param is None else param

    def home(_: Request) -> HTMLResponse:
        if WEB_INDEX.exists():
            return HTMLResponse(WEB_INDEX.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>Fonzi web UI bulunamadı.</h1>", status_code=500)

    def health(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "app": "fonzi",
                "version": __version__,
                "offline": bool(offline),
                "disclaimer": DISCLAIMER,
            }
        )

    def universe(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "bist30": BIST30_SYMBOLS,
                "core": [{"symbol": k, **v} for k, v in BIST100_CORE.items()],
                "funds": [{"code": k, "name": v} for k, v in POPULAR_FUNDS.items()],
                "presets": SCREEN_PRESETS,
                "strategies": STRATEGIES,
            }
        )

    def search(request: Request) -> JSONResponse:
        q = request.query_params.get("q", "").strip()
        if not q:
            return JSONResponse({"detail": "q parametresi gerekli"}, status_code=400)
        prov = MarketDataProvider(offline=_offline(request))
        return JSONResponse({"query": q, "results": prov.search(q)})

    def api_analyze(request: Request) -> JSONResponse:
        symbol = request.path_params["symbol"]
        period = request.query_params.get("period", "1y")
        interval = request.query_params.get("interval", "1d")
        try:
            rep = analyze_stock(symbol, period=period, interval=interval, offline=_offline(request))
            return JSONResponse(rep.model_dump())
        except Exception as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    def api_screen(request: Request) -> JSONResponse:
        qp = request.query_params
        preset = qp.get("preset", "ustad_pick")
        index = qp.get("index", "XU030")
        limit = _parse_int(qp.get("limit"), 18)
        rows = screen_universe(
            index=index,
            preset=preset,
            limit=limit,
            sector=qp.get("sector") or None,
            max_pe=_parse_float(qp.get("max_pe")),
            min_roe=_parse_float(qp.get("min_roe")),
            max_rsi=_parse_float(qp.get("max_rsi")),
            offline=_offline(request),
        )
        return JSONResponse({"preset": preset, "index": index, "count": len(rows), "results": rows})

    def api_scan(request: Request) -> JSONResponse:
        qp = request.query_params
        condition = qp.get("condition", "rsi < 45 and tech_score > 50")
        index = qp.get("index", "XU030")
        limit = _parse_int(qp.get("limit"), 18)
        try:
            rows = scan_condition(condition=condition, index=index, limit=limit, offline=_offline(request))
            return JSONResponse({"condition": condition, "count": len(rows), "results": rows})
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    def api_backtest(request: Request) -> JSONResponse:
        symbol = request.path_params["symbol"]
        qp = request.query_params
        strategy = qp.get("strategy", "supertrend_follow")
        period = qp.get("period", "1y")
        capital = _parse_float(qp.get("capital")) or 100_000.0
        commission = _parse_float(qp.get("commission"))
        if commission is None:
            commission = 0.002
        if capital <= 0:
            return JSONResponse({"detail": "capital sıfırdan büyük olmalıdır."}, status_code=400)
        try:
            res = run_backtest(
                symbol=symbol,
                strategy=strategy,
                period=period,
                capital=capital,
                commission=max(0.0, min(0.05, commission)),
                offline=_offline(request),
            )
            return JSONResponse(res.model_dump())
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    def api_chart(request: Request) -> FileResponse:
        symbol = request.path_params["symbol"]
        period = request.query_params.get("period", "1y")
        show_plan = _parse_bool(request.query_params.get("plan")) is not False
        try:
            res = make_chart(
                symbol,
                period=period,
                offline=_offline(request),
                show_plan=show_plan,
            )
            return FileResponse(res["path"], media_type="image/png", filename=Path(res["path"]).name)
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    def api_fund(request: Request) -> JSONResponse:
        code = request.path_params["code"]
        prov = MarketDataProvider(offline=_offline(request))
        return JSONResponse(prov.get_fund(code))

    def api_macro(request: Request) -> JSONResponse:
        prov = MarketDataProvider(offline=_offline(request))
        return JSONResponse(prov.get_macro().model_dump())

    def api_portfolio_get(request: Request) -> JSONResponse:
        store = PortfolioStore()
        return JSONResponse(store.summary(offline=_offline(request)))

    async def api_portfolio_add(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            symbol = str(body.get("symbol", "")).strip()
            shares = float(body.get("shares", 0))
            avg_cost = float(body.get("avg_cost", 0))
            notes = str(body.get("notes", ""))
            store = PortfolioStore()
            return JSONResponse(store.add_position(symbol, shares, avg_cost, notes))
        except Exception as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    def api_portfolio_delete(request: Request) -> JSONResponse:
        symbol = request.path_params["symbol"]
        store = PortfolioStore()
        ok = store.remove_position(symbol)
        return JSONResponse({"deleted": ok, "symbol": symbol.upper()})

    def api_cache_clear(_: Request) -> JSONResponse:
        return JSONResponse({"cleared_files": cache.clear()})

    routes = [
        Route("/", home, methods=["GET"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/universe", universe, methods=["GET"]),
        Route("/api/search", search, methods=["GET"]),
        Route("/api/analyze/{symbol}", api_analyze, methods=["GET"]),
        Route("/api/chart/{symbol}", api_chart, methods=["GET"]),
        Route("/api/screen", api_screen, methods=["GET"]),
        Route("/api/scan", api_scan, methods=["GET"]),
        Route("/api/backtest/{symbol}", api_backtest, methods=["GET"]),
        Route("/api/fund/{code}", api_fund, methods=["GET"]),
        Route("/api/macro", api_macro, methods=["GET"]),
        Route("/api/portfolio", api_portfolio_get, methods=["GET"]),
        Route("/api/portfolio", api_portfolio_add, methods=["POST"]),
        Route("/api/portfolio/{symbol}", api_portfolio_delete, methods=["DELETE"]),
        Route("/api/cache/clear", api_cache_clear, methods=["POST"]),
    ]
    return Starlette(routes=routes)


app = create_app()
