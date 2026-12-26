"""Fonzi 'Borsa Üstadı' Sentez Motoru.

Teknik, temel, analist beklentisi ve risk yönetimi metriklerini tek bir
açıklanabilir 0-100 skorda birleştirir ve Türkçe uzman yorumu üretir.
"""

from __future__ import annotations

from fonzi import DISCLAIMER
from fonzi.analysis.fundamental import analyze_fundamental
from fonzi.analysis.technical import analyze_technical
from fonzi.config import settings
from fonzi.data.provider import MarketDataProvider
from fonzi.data.universe import normalize_symbol
from fonzi.models import MasterAnalysisReport, VerdictLabel


def _sentiment_score(analyst: dict) -> float:
    rec = str(analyst.get("recommendation") or "").lower()
    base = {
        "strong_buy": 92.0,
        "strongbuy": 92.0,
        "buy": 76.0,
        "outperform": 72.0,
        "hold": 50.0,
        "neutral": 50.0,
        "underperform": 32.0,
        "sell": 22.0,
        "strong_sell": 10.0,
    }.get(rec, 50.0)
    upside = analyst.get("upside_pct")
    if isinstance(upside, (int, float)):
        if upside >= 35:
            base = min(100.0, base + 12.0)
        elif upside >= 15:
            base = min(100.0, base + 6.0)
        elif upside <= -10:
            base = max(0.0, base - 15.0)
    return round(base, 1)


def _score_to_verdict(score: float) -> VerdictLabel:
    if score >= 76:
        return "GÜÇLÜ ALIM ADAYI"
    if score >= 62:
        return "ALIM ADAYI"
    if score >= 46:
        return "NÖTR / İZLE"
    if score >= 32:
        return "ZAYIF / DİKKAT"
    return "SATIŞ BASKISI"


def _compute_kelly(score: float, rr: float | None) -> float | None:
    """Basit yarım-Kelly pozisyon büyüklüğü tahmini (% portföy, tavan %25)."""
    if rr is None or rr <= 0:
        return None
    # Skordan muhafazakar kazanma olasılığı türet
    p = max(0.30, min(0.72, 0.30 + (score / 100.0) * 0.42))
    q = 1.0 - p
    full_kelly = p - (q / rr)
    if full_kelly <= 0:
        return 0.0
    half_kelly = full_kelly * 0.5 * 100.0
    return round(min(25.0, half_kelly), 1)


def analyze_stock(
    symbol: str,
    period: str = "1y",
    interval: str = "1d",
    offline: bool | None = None,
    provider: MarketDataProvider | None = None,
) -> MasterAnalysisReport:
    """Bir BIST hissesi için tam kapsamlı Fonzi Borsa Üstadı raporu üretir."""
    sym = normalize_symbol(symbol)
    prov = provider or MarketDataProvider(offline=offline)

    hist, hist_src = prov.get_history(sym, period=period, interval=interval)
    info, info_src = prov.get_info(sym)
    financials = prov.get_financials(sym) if info_src != "demo" else {}
    news, _ = prov.get_news(sym, limit=6)
    analyst = prov.get_analyst_data(sym, info=info)

    is_demo = hist_src == "demo" or info_src == "demo"
    source = hist_src if hist_src != "demo" else info_src

    snapshot = prov.build_snapshot(sym, hist, info, source=hist_src)
    tech = analyze_technical(sym, hist, is_demo=(hist_src == "demo"))
    fund = analyze_fundamental(sym, info, price=snapshot.price, financials=financials, is_demo=(info_src == "demo"))

    sent_score = _sentiment_score(analyst)
    composite = round(
        tech.score * settings.weight_technical
        + fund.score * settings.weight_fundamental
        + sent_score * settings.weight_sentiment,
        1,
    )
    verdict = _score_to_verdict(composite)

    # Güven & Vade
    diff = abs(tech.score - fund.score)
    if diff <= 12:
        confidence = "Yüksek (Teknik ve Temel tam uyumlu)"
    elif diff <= 24:
        confidence = "Orta (Teknik ve Temel kısmen ayrışıyor)"
    else:
        confidence = "Düşük (Teknik ve Temel ters yönde — dikkatli zamanlama)"

    if fund.score >= 70 and tech.score < 50:
        horizon = "Orta-Uzun Vade (Değer toplama / dönüş bekle)"
    elif tech.score >= 70 and fund.score < 50:
        horizon = "Kısa Vade (Momentum trade — stop disiplini şart)"
    elif composite >= 68:
        horizon = "Kısa-Orta ve Uzun Vade (Uyumlu lider görünüm)"
    else:
        horizon = "İzleme / Savunmacı"

    # Boğa & Ayı Senaryoları
    bull_case: list[str] = []
    bear_case: list[str] = []

    if tech.score >= 60:
        bull_case.append(f"Teknik yapı pozitif ({tech.score:.0f}/100, {tech.trend_status}; {tech.buy_votes} al oyu).")
    if fund.strengths:
        bull_case.extend(fund.strengths[:4])
    if analyst.get("upside_pct") and analyst["upside_pct"] > 10:
        bull_case.append(
            f"Analist ortalama hedef fiyatı {analyst.get('target_mean_price')} TL (+%{analyst['upside_pct']:.1f} potansiyel)."
        )
    if fund.consensus_upside_pct and fund.consensus_upside_pct > 10:
        bull_case.append(
            f"İçsel değer modelleri konsensüsü {fund.consensus_fair_value:.2f} TL (+%{fund.consensus_upside_pct:.1f})."
        )

    if tech.score <= 45:
        bear_case.append(f"Teknik momentum zayıf ({tech.score:.0f}/100, {tech.sell_votes} sat oyu).")
    if fund.red_flags:
        bear_case.extend(fund.red_flags[:4])
    if analyst.get("upside_pct") is not None and analyst["upside_pct"] < 0:
        bear_case.append(f"Fiyat, analist ortalama hedef fiyatının üzerinde (%{analyst['upside_pct']:.1f}).")
    if fund.consensus_upside_pct is not None and fund.consensus_upside_pct < -10:
        bear_case.append(f"Değerleme modellerine göre hisse primli görünüyor (%{fund.consensus_upside_pct:.1f}).")
    if not bull_case:
        bull_case.append("Öne çıkan belirgin bir katalizör sinyali henüz oluşmadı; bilanço/kırılım izlenmeli.")
    if not bear_case:
        bear_case.append("Makro faiz/enflasyon oynaklığı ve genel BIST risk primi izlenmelidir.")

    kelly = _compute_kelly(composite, tech.trade_plan.risk_reward_t1 if tech.trade_plan else None)

    # Borsa Üstadı Yorumu
    demo_note = " [DEMO/ÇEVRİMDIŞI VERİ İLE ÜRETİLDİ]" if is_demo else ""
    tp_txt = ""
    if tech.trade_plan:
        tp_txt = (
            f" Disiplinli bir oyun planı için {tech.trade_plan.entry_low:.2f}–{tech.trade_plan.entry_high:.2f} TL "
            f"bölgesi izlenirken {tech.trade_plan.stop_loss:.2f} TL altı zarar-kes (stop-loss) eşiği olarak öne çıkıyor; "
            f"sıralı hedefler {tech.trade_plan.target_1:.2f} TL ve {tech.trade_plan.target_2:.2f} TL."
        )
    commentary = (
        f"{snapshot.name} ({sym}) tahtasına masadan sakin bir gözle baktığımızda{demo_note}: "
        f"Temel tarafta şirket {fund.score:.1f}/100 ({fund.quality_grade}) kalite puanıyla "
        f"\"{fund.valuation_status}\" konumunda. Teknik tarafta ise fiyat {snapshot.price:.2f} TL seviyesinde, "
        f"skor {tech.score:.1f}/100 ({tech.trend_status}). "
        f"Birleşik Fonzi Üstad Skoru {composite:.1f}/100 → {verdict}. "
        f"Güven düzeyi: {confidence}.{tp_txt} "
        f"Unutma: iyi hisse almak kadar doğru fiyatta ve doğru pozisyon büyüklüğüyle (Yarım-Kelly ≈ %{kelly or 0:.1f}) beklemek de ustalıktır."
    )

    return MasterAnalysisReport(
        symbol=sym,
        snapshot=snapshot,
        composite_score=composite,
        verdict=verdict,
        confidence=confidence,
        horizon=horizon,
        technical=tech,
        fundamental=fund,
        analyst_summary=analyst,
        recent_news=news,
        bull_case=bull_case,
        bear_case=bear_case,
        ustad_commentary=commentary,
        kelly_fraction_pct=kelly,
        is_demo=is_demo,
        source=source,
        disclaimer=DISCLAIMER,
    )
