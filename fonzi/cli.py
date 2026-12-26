"""Fonzi CLI — Terminalden Borsa Üstadı deneyimi."""

from __future__ import annotations

import json
import sys

import typer
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from fonzi import DISCLAIMER, __version__
from fonzi.analysis.backtest import STRATEGIES, run_backtest
from fonzi.charts import make_chart
from fonzi.analysis.master import analyze_stock
from fonzi.analysis.portfolio import PortfolioStore
from fonzi.analysis.screener import SCREEN_PRESETS, scan_condition, screen_universe
from fonzi.cache import cache
from fonzi.config import settings
from fonzi.data.provider import MarketDataProvider

app = typer.Typer(
    name="fonzi",
    help="Fonzi — BIST 100 Teknik & Temel Analiz, Backtest, TEFAS, MCP Sunucusu ve Borsa Üstadı Terminali",
    add_completion=False,
)
console = Console(force_terminal=None)

# Windows cp1254/cp1252 terminallerinde Türkçe & Unicode karakter koruması
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _score_color(score: float) -> str:
    if score >= 75:
        return "bold green"
    if score >= 60:
        return "green"
    if score >= 45:
        return "yellow"
    if score >= 30:
        return "orange3"
    return "bold red"


def _fmt_num(val: object, suffix: str = "") -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:,.2f}{suffix}"
    return f"{val}{suffix}"


@app.command()
def analyze(
    symbol: str = typer.Argument(..., help="BIST hisse kodu (ör: THYAO, GARAN, ASELS)"),
    period: str = typer.Option("1y", "--period", "-p", help="Veri dönemi (3mo, 6mo, 1y, 2y)"),
    offline: bool = typer.Option(False, "--offline", help="Çevrimdışı demo veri kullan"),
    as_json: bool = typer.Option(False, "--json", help="Çıktıyı JSON formatında yazdır"),
) -> None:
    """Bir hisse için tam kapsamlı Teknik + Temel + Borsa Üstadı analizi yapar."""
    rep = analyze_stock(symbol, period=period, offline=offline or settings.offline)

    if as_json:
        data = rep.model_dump()
        data["technical"].pop("series", None)
        typer.echo(json.dumps(data, ensure_ascii=False, indent=2, default=str))
        return

    badge = "[bold yellow]DEMO / ÇEVRİMDIŞI VERİ[/bold yellow]" if rep.is_demo else f"[green]CANLI ({rep.source})[/green]"
    chg = f"{rep.snapshot.change_pct:+.2f}%" if rep.snapshot.change_pct is not None else "-"
    header = (
        f"[bold white]{rep.snapshot.name} ({rep.symbol})[/bold white]  •  {rep.snapshot.sector}  •  {badge}\n"
        f"Fiyat: [bold cyan]{rep.snapshot.price:.2f} TL[/bold cyan] ({chg})  |  "
        f"Fonzi Üstad Skoru: [{_score_color(rep.composite_score)}]{rep.composite_score:.1f}/100[/{_score_color(rep.composite_score)}]  |  "
        f"Karar: [{_score_color(rep.composite_score)}]{rep.verdict}[/{_score_color(rep.composite_score)}]\n"
        f"Teknik: [{_score_color(rep.technical.score)}]{rep.technical.score:.1f}[/{_score_color(rep.technical.score)}] ({rep.technical.signal})  |  "
        f"Temel: [{_score_color(rep.fundamental.score)}]{rep.fundamental.score:.1f}[/{_score_color(rep.fundamental.score)}] (Not: {rep.fundamental.quality_grade})  |  "
        f"Vade: {rep.horizon}"
    )
    console.print(Panel(header, title="FONZİ BORSA ÜSTADI RAPORU", border_style="cyan", box=box.ROUNDED))

    # Teknik göstergeler & oylar
    t_tbl = Table(title="Teknik Analiz Oylaması", box=box.SIMPLE_HEAVY, show_lines=False)
    t_tbl.add_column("Gösterge", style="bold")
    t_tbl.add_column("Değer", justify="right")
    t_tbl.add_column("Sinyal", justify="center")
    t_tbl.add_column("Yorum")
    for v in rep.technical.votes:
        c = "green" if "AL" in v.signal else ("red" if "SAT" in v.signal else "yellow")
        t_tbl.add_row(v.name, _fmt_num(v.value), f"[{c}]{v.signal}[/{c}]", v.comment)
    console.print(t_tbl)

    # İşlem planı & Pivotlar
    if rep.technical.trade_plan:
        tp = rep.technical.trade_plan
        plan_txt = (
            f"Giriş Bölgesi: [cyan]{tp.entry_low:.2f} - {tp.entry_high:.2f} TL[/cyan]  |  "
            f"Stop-Loss: [red]{tp.stop_loss:.2f} TL[/red] (Risk %{tp.risk_pct:.1f})\n"
            f"Hedef 1: [green]{tp.target_1:.2f} TL[/green] (R:R {tp.risk_reward_t1})  |  "
            f"Hedef 2: [green]{tp.target_2:.2f} TL[/green] (R:R {tp.risk_reward_t2})  |  "
            f"Hedef 3: [green]{tp.target_3:.2f} TL[/green]\n"
            f"Yarım-Kelly Pozisyon: %{rep.kelly_fraction_pct or 0:.1f}  |  Önerilen Risk-Bazlı Pay: %{tp.suggested_position_pct or 0:.1f}"
        )
        console.print(Panel(plan_txt, title="Oyun Planı & Risk Yönetimi", border_style="blue"))

    # Temel oranlar & Değerleme
    f_tbl = Table(title="Temel Rasyolar & Kalite", box=box.SIMPLE_HEAVY)
    f_tbl.add_column("Metrik", style="bold")
    f_tbl.add_column("Değer", justify="right")
    for k, val in rep.fundamental.ratios.items():
        f_tbl.add_row(k, _fmt_num(val))
    if rep.fundamental.piotroski_score is not None:
        f_tbl.add_row("Piotroski F-Score", f"{rep.fundamental.piotroski_score} / 9")
    if rep.fundamental.altman_z_score is not None:
        f_tbl.add_row("Altman Z-Score", f"{rep.fundamental.altman_z_score:.2f} ({rep.fundamental.altman_zone})")
    if rep.fundamental.buffett_score is not None:
        f_tbl.add_row("Buffett Kalite Skoru", f"{rep.fundamental.buffett_score:.0f} / 100")
    console.print(f_tbl)

    if rep.fundamental.valuations:
        v_tbl = Table(title="İçsel Değer / Değerleme Modelleri", box=box.SIMPLE_HEAVY)
        v_tbl.add_column("Model", style="bold")
        v_tbl.add_column("Adil Değer (TL)", justify="right")
        v_tbl.add_column("Potansiyel", justify="right")
        v_tbl.add_column("Not")
        for m in rep.fundamental.valuations:
            up_str = f"{m.upside_pct:+.1f}%" if m.upside_pct is not None else "-"
            uc = "green" if (m.upside_pct or 0) > 0 else "red"
            v_tbl.add_row(m.model, _fmt_num(m.fair_value), f"[{uc}]{up_str}[/{uc}]", m.note)
        console.print(v_tbl)

    # Boğa / Ayı & Üstad Yorumu
    console.print(Panel(rep.ustad_commentary, title="Üstadın Masadan Notu", border_style="green"))
    console.print(f"[dim]{DISCLAIMER}[/dim]")


@app.command()
def compare(
    symbols: list[str] = typer.Argument(..., help="Karşılaştırılacak BIST hisseleri (ör: THYAO PGSUS GARAN)"),
    offline: bool = typer.Option(False, "--offline", help="Çevrimdışı demo veri kullan"),
) -> None:
    """Birden fazla BIST hissesini yan yana karşılaştırır."""
    tbl = Table(title="Fonzi Hisse Karşılaştırma", box=box.SIMPLE_HEAVY, pad_edge=False)
    for col in ("Sembol", "Fiyat", "Üstad", "Tek.", "Tem.", "Not", "F/K", "PD/DD", "ROE%", "RSI", "Pot.%", "Karar"):
        tbl.add_column(col, no_wrap=True, justify="right" if col not in ("Sembol", "Karar", "Not") else "left")

    prov = MarketDataProvider(offline=offline or settings.offline)
    for sym in symbols:
        rep = analyze_stock(sym, period="1y", offline=offline or settings.offline, provider=prov)
        r = rep.fundamental.ratios
        ind = rep.technical.indicators
        tbl.add_row(
            rep.symbol,
            f"{rep.snapshot.price:.2f}",
            f"[{_score_color(rep.composite_score)}]{rep.composite_score:.1f}[/{_score_color(rep.composite_score)}]",
            f"{rep.technical.score:.1f}",
            f"{rep.fundamental.score:.1f}",
            rep.fundamental.quality_grade,
            _fmt_num(r.get("F/K (P/E)")),
            _fmt_num(r.get("PD/DD (P/B)")),
            _fmt_num(r.get("ROE (%)")),
            _fmt_num(ind.get("RSI14")),
            f"{rep.fundamental.consensus_upside_pct:+.1f}%" if rep.fundamental.consensus_upside_pct is not None else "-",
            rep.verdict,
        )
    console.print(tbl)


@app.command()
def screen(
    preset: str = typer.Option("ustad_pick", "--preset", "-s", help=f"Şablon: {', '.join(SCREEN_PRESETS.keys())}"),
    index: str = typer.Option("XU030", "--index", "-i", help="Endeks (XU030, XU100)"),
    limit: int = typer.Option(18, "--limit", "-n", help="Taranacak maksimum hisse sayısı"),
    offline: bool = typer.Option(False, "--offline", help="Çevrimdışı demo veri kullan"),
) -> None:
    """BIST hisselerini hazır Fonzi şablonlarıyla tarar."""
    rows = screen_universe(index=index, preset=preset, limit=limit, offline=offline or settings.offline)
    title = SCREEN_PRESETS.get(preset, {}).get("label", preset)
    tbl = Table(title=f"Fonzi Tarama — {title} ({index})", box=box.ROUNDED)
    for col in ("Sembol", "Sektör", "Fiyat", "Üstad", "Teknik", "Temel", "F/K", "ROE%", "RSI", "Karar"):
        tbl.add_column(col)
    for r in rows:
        tbl.add_row(
            r["symbol"],
            r["sector"],
            f"{r['price']:.2f}",
            f"[{_score_color(r['composite_score'])}]{r['composite_score']:.1f}[/{_score_color(r['composite_score'])}]",
            f"{r['tech_score']:.1f}",
            f"{r['fund_score']:.1f}",
            _fmt_num(r["pe"]),
            _fmt_num(r["roe"]),
            _fmt_num(r["rsi"]),
            r["verdict"],
        )
    console.print(tbl)


@app.command()
def scan(
    condition: str = typer.Argument(..., help="Koşul ifadesi (ör: 'rsi < 45 and pe < 12')"),
    index: str = typer.Option("XU030", "--index", "-i"),
    limit: int = typer.Option(18, "--limit", "-n"),
    offline: bool = typer.Option(False, "--offline"),
) -> None:
    """Koşul ifadesiyle teknik/temel tarama yapar."""
    rows = scan_condition(condition=condition, index=index, limit=limit, offline=offline or settings.offline)
    tbl = Table(title=f"Fonzi Scanner: {condition}", box=box.ROUNDED)
    for col in ("Sembol", "Fiyat", "Üstad", "RSI", "F/K", "PD/DD", "ROE%", "Karar"):
        tbl.add_column(col)
    for r in rows:
        tbl.add_row(
            r["symbol"], f"{r['price']:.2f}", f"{r['composite_score']:.1f}",
            _fmt_num(r["rsi"]), _fmt_num(r["pe"]), _fmt_num(r["pb"]), _fmt_num(r["roe"]), r["verdict"],
        )
    console.print(tbl)


@app.command()
def backtest(
    symbol: str = typer.Argument(..., help="BIST hisse kodu"),
    strategy: str = typer.Option("supertrend_follow", "--strategy", "-s", help=f"Strateji: {', '.join(STRATEGIES.keys())}"),
    period: str = typer.Option("1y", "--period", "-p"),
    capital: float = typer.Option(100_000.0, "--capital", "-c"),
    offline: bool = typer.Option(False, "--offline"),
) -> None:
    """Strateji backtest simülasyonu çalıştırır."""
    res = run_backtest(symbol, strategy=strategy, period=period, capital=capital, offline=offline or settings.offline)
    ret_c = "green" if res.total_return_pct >= 0 else "red"
    txt = (
        f"Strateji: [bold]{STRATEGIES[res.strategy]}[/bold]\n"
        f"Başlangıç: {res.initial_capital:,.2f} TL  →  Bitiş: [bold]{res.final_capital:,.2f} TL[/bold]\n"
        f"Strateji Getirisi: [{ret_c}]{res.total_return_pct:+.2f}%[/{ret_c}]  |  "
        f"Al-Tut Getirisi: {res.buy_hold_return_pct:+.2f}%  |  Alpha: {res.alpha_pct:+.2f}%\n"
        f"Max Drawdown: [red]{res.max_drawdown_pct:.2f}%[/red]  |  Sharpe: {_fmt_num(res.sharpe_ratio)}  |  Sortino: {_fmt_num(res.sortino_ratio)}\n"
        f"İşlem Sayısı: {res.total_trades}  |  Kazanma Oranı: %{res.win_rate_pct:.1f}  |  Profit Factor: {_fmt_num(res.profit_factor)}"
    )
    console.print(Panel(txt, title=f"FONZİ BACKTEST — {res.symbol} ({period})", border_style="magenta"))


@app.command()
def chart(
    symbol: str = typer.Argument(..., help="BIST hisse kodu (ör: THYAO, GARAN, ASELS)"),
    period: str = typer.Option("1y", "--period", "-p", help="Veri dönemi (3mo, 6mo, 1y, 2y)"),
    offline: bool = typer.Option(False, "--offline", help="Çevrimdışı demo veri kullan"),
    no_plan: bool = typer.Option(False, "--no-plan", help="İşlem planı seviyelerini grafiğe çizme"),
    output: str | None = typer.Option(None, "--output", "-o", help="PNG çıktı dizini"),
) -> None:
    """Mum, SMA/Bollinger/SuperTrend, hacim, RSI ve MACD içeren PNG grafik üretir."""
    res = make_chart(
        symbol,
        period=period,
        offline=offline or settings.offline,
        show_plan=not no_plan,
        output_dir=output,
    )
    txt = (
        f"Sembol: [bold]{res['symbol']}[/bold] ({res['name']})  |  Dönem: {res['period']}  |  {res['bars']} bar\n"
        f"Son Fiyat: [bold cyan]{res['last_close']:,.2f} TL[/bold cyan] ({res['change_pct']:+.2f}%)  |  "
        f"Teknik Skor: {res['technical_score']:.1f}/100 ({res['signal']})\n"
        f"Veri: {res['source']}{' [DEMO]' if res['is_demo'] else ''}\n"
        f"PNG: [bold green]{res['path']}[/bold green]"
    )
    console.print(Panel(txt, title="FONZI PNG GRAFİK", border_style="cyan"))


@app.command()
def fund(
    code: str = typer.Argument(..., help="TEFAS fon kodu (ör: AAK, MAC, NNF)"),
    offline: bool = typer.Option(False, "--offline"),
) -> None:
    """TEFAS yatırım fonu bilgilerini ve performansını gösterir."""
    prov = MarketDataProvider(offline=offline or settings.offline)
    data = prov.get_fund(code)
    badge = " [DEMO]" if data.get("is_demo") else ""
    txt = (
        f"[bold]{data.get('name')} ({data.get('code')}){badge}[/bold]\n"
        f"Fiyat: {_fmt_num(data.get('price'), ' TL')}  |  Yönetim Ücreti: %{_fmt_num(data.get('management_fee'))}\n"
        f"1A: %{_fmt_num(data.get('return_1m'))}  |  3A: %{_fmt_num(data.get('return_3m'))}  |  "
        f"6A: %{_fmt_num(data.get('return_6m'))}  |  1Y: %{_fmt_num(data.get('return_1y'))}\n"
        f"Sharpe: {_fmt_num(data.get('sharpe_ratio'))}  |  Volatilite: %{_fmt_num(data.get('volatility'))}"
    )
    console.print(Panel(txt, title="TEFAS FON RAPORU", border_style="cyan"))


@app.command()
def macro(offline: bool = typer.Option(False, "--offline")) -> None:
    """TCMB faiz, enflasyon, döviz, altın ve BIST endeks özetini gösterir."""
    prov = MarketDataProvider(offline=offline or settings.offline)
    snap = prov.get_macro()
    badge = " [DEMO]" if snap.is_demo else ""
    console.print(
        Panel(
            f"TCMB Politika Faizi: [bold]%{_fmt_num(snap.policy_rate)}[/bold]  |  "
            f"Risksiz Oran: [bold]%{_fmt_num(snap.risk_free_rate)}[/bold]  |  "
            f"Enflasyon: {snap.inflation_latest}",
            title=f"FONZİ MAKRO ÖZET{badge}",
            border_style="yellow",
        )
    )
    tbl = Table(title="Piyasalar", box=box.SIMPLE_HEAVY)
    tbl.add_column("Enstrüman")
    tbl.add_column("Fiyat", justify="right")
    tbl.add_column("Değişim %", justify="right")
    for item in [*snap.indices, *snap.fx, *snap.crypto]:
        chg = item.get("change_pct")
        c = "green" if (chg or 0) >= 0 else "red"
        tbl.add_row(str(item.get("name") or item.get("symbol")), _fmt_num(item.get("price")), f"[{c}]{_fmt_num(chg, '%')}[/{c}]")
    console.print(tbl)


@app.command()
def portfolio(
    add: str | None = typer.Option(None, "--add", help="Portföye eklenecek sembol"),
    shares: float = typer.Option(0.0, "--shares", help="Adet"),
    cost: float = typer.Option(0.0, "--cost", help="Ortalama maliyet (TL)"),
    remove: str | None = typer.Option(None, "--remove", help="Silinecek sembol"),
    offline: bool = typer.Option(False, "--offline"),
) -> None:
    """Yerel SQLite portföy takibi."""
    store = PortfolioStore()
    if add:
        res = store.add_position(add, shares, cost)
        console.print(f"[green]Kaydedildi:[/green] {res}")
    if remove:
        ok = store.remove_position(remove)
        console.print(f"Silindi ({remove}): {ok}")
    summary = store.summary(offline=offline or settings.offline)
    tbl = Table(title="Fonzi Portföy", box=box.ROUNDED)
    for col in ("Sembol", "Adet", "Maliyet", "Fiyat", "Değer (TL)", "K/Z (TL)", "K/Z %", "Ağırlık %"):
        tbl.add_column(col, justify="right" if col != "Sembol" else "left")
    for p in summary["positions"]:
        c = "green" if p["pnl"] >= 0 else "red"
        tbl.add_row(
            p["symbol"], f"{p['shares']:.2f}", f"{p['avg_cost']:.2f}", f"{p['price']:.2f}",
            f"{p['value']:,.2f}", f"[{c}]{p['pnl']:+,.2f}[/{c}]", f"[{c}]{p['pnl_pct']:+.2f}%[/{c}]", f"{p['weight_pct']:.1f}%",
        )
    console.print(tbl)
    console.print(
        f"Toplam Maliyet: {summary['total_cost']:,.2f} TL  |  Toplam Değer: [bold]{summary['total_value']:,.2f} TL[/bold]  |  "
        f"Net K/Z: {summary['total_pnl']:+,.2f} TL ({summary['total_pnl_pct']:+.2f}%)"
    )


@app.command()
def web(
    host: str = typer.Option(settings.host, "--host"),
    port: int = typer.Option(settings.port, "--port"),
    offline: bool = typer.Option(False, "--offline", help="Demo/çevrimdışı verilerle başlat"),
) -> None:
    """Fonzi Borsa Üstadı Web Terminalini başlatır."""
    import uvicorn

    from fonzi.api.server import create_app

    console.print(f"[bold green]Fonzi Web Terminali[/bold green] başlatılıyor: http://{host}:{port}")
    uvicorn.run(create_app(offline=offline or settings.offline), host=host, port=port)


@app.command()
def mcp(offline: bool = typer.Option(False, "--offline", help="MCP sunucusunu çevrimdışı modda çalıştır")) -> None:
    """Salt-okunur Fonzi MCP sunucusunu (stdio) başlatır."""
    from fonzi.mcp_server import run_mcp_server

    run_mcp_server(offline=offline or settings.offline)


@app.command("clear-cache")
def clear_cache() -> None:
    """Disk önbelleğini temizler."""
    n = cache.clear()
    console.print(f"[green]{n} önbellek dosyası temizlendi.[/green]")


@app.command()
def version() -> None:
    """Fonzi sürüm bilgisini gösterir."""
    console.print(f"fonzi v{__version__}")


if __name__ == "__main__":
    app()
