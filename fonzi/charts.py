"""Fonzi PNG grafik üretimi (matplotlib Agg, karanlık tema).

Fiyat mumları + SMA20/50/200 + Bollinger + SuperTrend + işlem planı,
hacim, RSI(14) ve MACD panellerini tek bir yüksek çözünürlüklü PNG'ye çizer.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Rectangle

from fonzi import DISCLAIMER
from fonzi.analysis.technical import analyze_technical, enrich_dataframe
from fonzi.config import settings
from fonzi.data.provider import MarketDataProvider
from fonzi.data.universe import normalize_symbol

# Web terminali ile aynı renk paleti
BG = "#070b14"
BG_2 = "#0d1424"
CARD = "#111a2e"
BORDER = "#1f2e4d"
TEXT = "#e6edf7"
MUTED = "#8ea0bf"
GREEN = "#10b981"
RED = "#f43f5e"
AMBER = "#f59e0b"
CYAN = "#38bdf8"
VIOLET = "#a78bfa"


def _setup_fonts() -> None:
    """Türkçe karakterleri destekleyen bir font seç."""
    from matplotlib import font_manager as fm

    available = {f.name for f in fm.fontManager.ttflist}
    for name in ("Segoe UI", "Arial", "Calibri", "DejaVu Sans"):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 9


def _fmt_price(val: float | None) -> str:
    return f"{val:,.2f} TL" if val is not None else "-"


def _draw_candles(ax: plt.Axes, df: pd.DataFrame, width: float) -> None:
    """Mum gövdesi ve fitillerini çizer."""
    up = df["Close"] >= df["Open"]
    for mask, color in ((up, GREEN), (~up, RED)):
        sub = df[mask]
        if sub.empty:
            continue
        xs = [mdates.date2num(d) for d in sub.index]
        ax.vlines(xs, sub["Low"], sub["High"], color=color, linewidth=1.0, alpha=0.9)
        bottoms = np.minimum(sub["Open"], sub["Close"])
        heights = np.maximum((sub["Close"] - sub["Open"]).abs(), (df["Close"].max() - df["Close"].min()) * 0.0015)
        rects = [
            Rectangle((x - width / 2, bottom), width, height, facecolor=color, edgecolor=color, linewidth=0.4)
            for x, bottom, height in zip(xs, bottoms, heights)
        ]
        ax.add_collection(PatchCollection(rects, match_original=True))


def _supertrend_segments(ax: plt.Axes, edf: pd.DataFrame) -> None:
    """SuperTrend yönüne göre yeşil/kırmızı kesintili çizgi."""
    st = edf["SUPERTREND"]
    direction = edf["SUPERTREND_DIR"]
    valid = st.notna() & direction.notna()
    if not valid.any():
        return
    xs = mdates.date2num(edf.index.to_numpy())
    ys = st.to_numpy(dtype=float)
    dirs = direction.to_numpy()
    points = np.array([xs, ys]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    colors = [GREEN if dirs[i] == 1 else RED for i in range(len(segments))]
    lc = LineCollection(segments, colors=colors, linewidths=1.2, alpha=0.9)
    ax.add_collection(lc)


def _style_axis(ax: plt.Axes, ylabel: str | None = None) -> None:
    ax.set_facecolor(CARD)
    ax.grid(True, color=BORDER, linewidth=0.6, alpha=0.65)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=8, labelpad=6)


def make_chart(
    symbol: str,
    period: str = "1y",
    offline: bool | None = None,
    provider: MarketDataProvider | None = None,
    output_dir: Path | str | None = None,
    show_plan: bool = True,
) -> dict[str, Any]:
    """Bir BIST hissesinin kapsamlı teknik PNG grafiğini üretir ve yolunu döndürür."""
    sym = normalize_symbol(symbol)
    prov = provider or MarketDataProvider(offline=offline)
    df, source = prov.get_history(sym, period=period, interval="1d")
    if df is None or df.empty:
        raise ValueError(f"{sym} için {period} verisi bulunamadı.")

    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()

    edf = enrich_dataframe(df)
    tech = analyze_technical(sym, df, is_demo=(source == "demo"))

    info, info_src = prov.get_info(sym)
    name = str(info.get("name") or info.get("longName") or sym)
    is_demo = source == "demo" or info_src == "demo"

    _setup_fonts()
    fig = plt.figure(figsize=(15, 11), facecolor=BG)
    gs = fig.add_gridspec(
        4, 1, height_ratios=[3.6, 0.85, 1.0, 1.0], hspace=0.07, left=0.075, right=0.975, top=0.915, bottom=0.075
    )
    ax_p, ax_v, ax_r, ax_m = [fig.add_subplot(gs[i]) for i in range(4)]

    # --- Başlık ---
    last = float(edf["Close"].iloc[-1])
    first = float(edf["Close"].iloc[0])
    chg_pct = ((last / first) - 1.0) * 100.0 if first else 0.0
    chg_color = GREEN if chg_pct >= 0 else RED
    badge = "DEMO / ÇEVRİMDIŞI VERİ" if is_demo else f"CANLI · {source.upper()}"
    title = f"FONZI  ·  {sym}  ·  {name}"
    subtitle = (
        f"{period.upper()}  |  Son: {last:,.2f} TL ({chg_pct:+.2f}%)  |  "
        f"Üstad Teknik Skor: {tech.score:.1f}/100 ({tech.signal})  |  {badge}"
    )
    fig.text(0.075, 0.968, title, color=TEXT, fontsize=15, fontweight="bold")
    fig.text(0.075, 0.938, subtitle, color=chg_color if chg_pct >= 0 else MUTED, fontsize=10)

    # --- 1) Fiyat + indikatörler ---
    _style_axis(ax_p)
    span = max(1, int(len(edf) * 0.008))
    _draw_candles(ax_p, edf, width=max(0.6, span * 0.65))

    ax_p.plot(edf.index, edf["BB_UPPER"], color=CYAN, lw=0.8, alpha=0.35)
    ax_p.plot(edf.index, edf["BB_LOWER"], color=CYAN, lw=0.8, alpha=0.35)
    ax_p.fill_between(edf.index, edf["BB_LOWER"], edf["BB_UPPER"], color=CYAN, alpha=0.035)
    ax_p.plot(edf.index, edf["SMA20"], color=CYAN, lw=1.1, alpha=0.9, label="SMA20")
    ax_p.plot(edf.index, edf["SMA50"], color=AMBER, lw=1.3, label="SMA50")
    ax_p.plot(edf.index, edf["SMA200"], color=VIOLET, lw=1.3, label="SMA200")
    _supertrend_segments(ax_p, edf)
    ax_p.plot([], [], color=GREEN, lw=1.2, label="SuperTrend ↑")
    ax_p.plot([], [], color=RED, lw=1.2, label="SuperTrend ↓")
    ax_p.scatter(
        [edf.index[-1]],
        [last],
        s=42,
        color=chg_color,
        edgecolor=TEXT,
        linewidth=0.7,
        zorder=6,
    )

    lo, hi = float(edf["Low"].min()), float(edf["High"].max())
    pad = max((hi - lo) * 0.06, hi * 0.01)
    y_min, y_max = lo - pad, hi + pad

    if show_plan and tech.trade_plan:
        tp = tech.trade_plan
        ax_p.axhspan(tp.entry_low, tp.entry_high, color=CYAN, alpha=0.10)
        levels = [
            (tp.stop_loss, "Stop", RED),
            (tp.target_1, "T1", GREEN),
            (tp.target_2, "T2", GREEN),
        ]
        for val, label, color in levels:
            if val is not None:
                ax_p.axhline(val, color=color, lw=0.9, ls="--", alpha=0.85)
                ax_p.text(
                    0.995, val, f" {label} {val:,.2f}", transform=ax_p.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=8, color=color,
                    bbox={"facecolor": BG, "edgecolor": "none", "alpha": 0.75, "pad": 0.8},
                )
                if val < y_min:
                    y_min = val - pad
                if val > y_max:
                    y_max = val + pad
    ax_p.set_ylim(y_min, y_max)

    ax_p.legend(loc="upper left", ncol=6, frameon=False, fontsize=8, labelcolor=TEXT, handlelength=1.8)
    ax_p.set_ylabel("Fiyat (TL)", color=MUTED, fontsize=8, labelpad=6)
    ax_p.set_title(
        f"Teknik: {tech.summary_tr}",
        loc="left", color=MUTED, fontsize=8, pad=5,
    )

    # --- 2) Hacim ---
    _style_axis(ax_v)
    colors = [GREEN if c >= o else RED for c, o in zip(edf["Close"], edf["Open"])]
    ax_v.bar(edf.index, edf["Volume"], color=colors, width=max(0.8, span * 0.7), alpha=0.65)
    vol_ma = edf["Volume"].rolling(20).mean()
    ax_v.plot(edf.index, vol_ma, color=AMBER, lw=1.0, alpha=0.9)
    ax_v.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else f"{x/1e3:.0f}K"))
    ax_v.set_ylabel("Hacim", color=MUTED, fontsize=8, labelpad=6)

    # --- 3) RSI(14) ---
    _style_axis(ax_r)
    rsi = edf["RSI14"]
    ax_r.axhspan(30, 70, color=VIOLET, alpha=0.05)
    ax_r.axhline(70, color=RED, lw=0.8, ls="--", alpha=0.7)
    ax_r.axhline(30, color=GREEN, lw=0.8, ls="--", alpha=0.7)
    ax_r.plot(edf.index, rsi, color=VIOLET, lw=1.3)
    rsi_last = float(rsi.dropna().iloc[-1]) if rsi.dropna().size else 50.0
    ax_r.scatter([edf.index[-1]], [rsi_last], s=24, color=VIOLET, zorder=5)
    ax_r.set_ylim(0, 100)
    ax_r.set_yticks([30, 50, 70])
    ax_r.set_ylabel("RSI(14)", color=MUTED, fontsize=8, labelpad=6)
    ax_r.text(0.995, 0.88, f"RSI: {rsi_last:.1f}", transform=ax_r.transAxes, ha="right", color=VIOLET, fontsize=8)

    # --- 4) MACD ---
    _style_axis(ax_m)
    hist = edf["MACD_HIST"]
    ax_m.bar(edf.index, hist, color=[GREEN if v >= 0 else RED for v in hist.fillna(0)], width=max(0.8, span * 0.7), alpha=0.65)
    ax_m.plot(edf.index, edf["MACD"], color=CYAN, lw=1.1, label="MACD")
    ax_m.plot(edf.index, edf["MACD_SIGNAL"], color=AMBER, lw=1.1, label="Sinyal")
    ax_m.axhline(0, color=BORDER, lw=0.8)
    ax_m.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=TEXT, ncol=2)
    ax_m.set_ylabel("MACD", color=MUTED, fontsize=8, labelpad=6)

    # X ekseni
    ax_m.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=12))
    ax_m.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    for ax in (ax_p, ax_v, ax_r):
        ax.tick_params(labelbottom=False)

    fig.text(
        0.075, 0.018,
        f"FONZI BORSA ÜSTADI  ·  {date.today():%Y-%m-%d}  ·  {DISCLAIMER}",
        color=MUTED, fontsize=7,
    )

    out_dir = Path(output_dir) if output_dir is not None else settings.chart_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", sym)
    out = out_dir / f"FONZI-{safe}-{period}-{date.today():%Y%m%d}.png"
    fig.savefig(out, dpi=150, facecolor=BG, edgecolor=BG, bbox_inches="tight")
    plt.close(fig)

    return {
        "ok": True,
        "symbol": sym,
        "name": name,
        "period": period,
        "path": str(out.resolve()),
        "bars": int(len(edf)),
        "last_close": round(last, 2),
        "change_pct": round(chg_pct, 2),
        "technical_score": tech.score,
        "signal": tech.signal,
        "source": source,
        "is_demo": is_demo,
        "trade_plan": tech.trade_plan.model_dump() if (show_plan and tech.trade_plan) else None,
        "note": "PNG grafik üretildi; açmak için dosya yolunu kullanabilir veya web terminalindeki PNG bağlantısını tıklayabilirsin.",
    }
