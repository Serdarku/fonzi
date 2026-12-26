"""Fonzi Temel Analiz ve Değerleme Motoru.

Temel rasyolar, Piotroski F-Score (0-9), Altman Z-Score, Buffett Kalite Skoru,
Graham Sayısı, Peter Lynch / PEG adil değeri ve çarpan bazlı içsel değer tahmini üretir.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from fonzi.models import FundamentalReport, ValuationModelResult


def _sf(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _pct(val: Any) -> float | None:
    """Ondalık oran (0.24) veya yüzde (24.0) değerini yüzdeye normalize eder."""
    f = _sf(val)
    if f is None:
        return None
    if abs(f) <= 2.0:
        return round(f * 100.0, 2)
    return round(f, 2)


def _ratio_debt_equity(val: Any) -> float | None:
    """Borç/Özkaynak oranını kat (ör: 0.65) formatına normalize eder."""
    f = _sf(val)
    if f is None:
        return None
    if f > 8.0:
        return round(f / 100.0, 2)
    return round(f, 2)


def _find_row_val(df: pd.DataFrame | None, keywords: tuple[str, ...], col_idx: int = 0) -> float | None:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    if col_idx >= len(df.columns):
        return None
    idx_lower = [str(i).lower() for i in df.index]
    for kw in keywords:
        for pos, name in enumerate(idx_lower):
            if kw in name:
                return _sf(df.iloc[pos, col_idx])
    return None


def _compute_piotroski(info: dict[str, Any], financials: dict[str, pd.DataFrame]) -> tuple[int | None, dict[str, bool]]:
    details: dict[str, bool] = {}

    # 1) Canlı mali tablolardan dene
    bs = financials.get("balance_sheet")
    inc = financials.get("income_stmt")
    cf = financials.get("cashflow")

    if isinstance(bs, pd.DataFrame) and isinstance(inc, pd.DataFrame) and bs.shape[1] >= 2 and inc.shape[1] >= 2:
        ni_now = _find_row_val(inc, ("net income", "dönem kar", "donem kar"), 0)
        ni_prev = _find_row_val(inc, ("net income", "dönem kar", "donem kar"), 1)
        ta_now = _find_row_val(bs, ("total assets", "toplam varlık", "toplam aktif"), 0)
        ta_prev = _find_row_val(bs, ("total assets", "toplam varlık", "toplam aktif"), 1)
        ocf_now = _find_row_val(cf, ("operating cash", "işletme faaliyet", "faaliyetlerden"), 0)
        lt_debt_now = _find_row_val(bs, ("long term debt", "uzun vadeli borç", "uzun vadeli finansal"), 0) or 0.0
        lt_debt_prev = _find_row_val(bs, ("long term debt", "uzun vadeli borç", "uzun vadeli finansal"), 1) or 0.0
        ca_now = _find_row_val(bs, ("current assets", "dönen varlık"), 0)
        cl_now = _find_row_val(bs, ("current liabilities", "kısa vadeli yükümlülük"), 0)
        ca_prev = _find_row_val(bs, ("current assets", "dönen varlık"), 1)
        cl_prev = _find_row_val(bs, ("current liabilities", "kısa vadeli yükümlülük"), 1)
        rev_now = _find_row_val(inc, ("total revenue", "revenue", "satış gelir", "hasılat"), 0)
        rev_prev = _find_row_val(inc, ("total revenue", "revenue", "satış gelir", "hasılat"), 1)
        gp_now = _find_row_val(inc, ("gross profit", "brüt kar"), 0)
        gp_prev = _find_row_val(inc, ("gross profit", "brüt kar"), 1)

        if ni_now is not None and ta_now and ta_now > 0:
            roa_now = ni_now / ta_now
            details["Pozitif Net Kar"] = ni_now > 0
            details["Pozitif ROA"] = roa_now > 0
            if ni_prev is not None and ta_prev and ta_prev > 0:
                details["Artan ROA"] = roa_now > (ni_prev / ta_prev)
            if ocf_now is not None:
                details["Pozitif Faaliyet Nakit Akışı"] = ocf_now > 0
                details["Nakit Akışı > Net Kar (Tahakkuk Kalitesi)"] = ocf_now > ni_now
            if ta_prev and ta_prev > 0:
                details["Azalan Uzun Vadeli Kaldıraç"] = (lt_debt_now / ta_now) <= (lt_debt_prev / ta_prev)
            if ca_now and cl_now and cl_now > 0 and ca_prev and cl_prev and cl_prev > 0:
                details["Artan Cari Oran"] = (ca_now / cl_now) > (ca_prev / cl_prev)
            if gp_now is not None and rev_now and rev_now > 0 and gp_prev is not None and rev_prev and rev_prev > 0:
                details["Artan Brüt Kar Marjı"] = (gp_now / rev_now) > (gp_prev / rev_prev)
            if rev_now is not None and rev_prev is not None and ta_prev and ta_prev > 0:
                details["Artan Aktif Devir Hızı"] = (rev_now / ta_now) > (rev_prev / ta_prev)
            # Pay seyrelmesi bilgisi yoksa nötr kabul etmeyip sadece mevcut olanlardan skorla
            if len(details) >= 5:
                score = sum(1 for v in details.values() if v)
                return min(9, int(round(score * (9 / len(details))))), details

    # 2) Demo / Özet rasyo fallback (mevcutsa)
    if "_demo_net_income_positive" in info:
        roa = _sf(info.get("returnOnAssets"))
        prev_roa = _sf(info.get("_demo_prev_roa"))
        dte = _ratio_debt_equity(info.get("debtToEquity"))
        prev_lev = _sf(info.get("_demo_prev_leverage"))
        cr = _sf(info.get("currentRatio"))
        prev_cr = _sf(info.get("_demo_prev_current_ratio"))
        gm = _sf(info.get("grossMargins"))
        prev_gm = _sf(info.get("_demo_prev_gross_margin"))
        at = _sf(info.get("_demo_asset_turnover"))
        prev_at = _sf(info.get("_demo_prev_asset_turnover"))

        details = {
            "Pozitif Net Kar": bool(info.get("_demo_net_income_positive")),
            "Pozitif ROA": (roa or 0) > 0,
            "Pozitif Faaliyet Nakit Akışı": bool(info.get("_demo_ocf_positive")),
            "Nakit Akışı > Net Kar (Kalite)": bool(info.get("_demo_accruals_good")),
            "Artan ROA": (roa or 0) > (prev_roa or 0),
            "Azalan Kaldıraç": (dte if dte is not None else 1.0) <= (prev_lev if prev_lev is not None else 1.0),
            "Artan Cari Oran": (cr if cr is not None else 1.0) >= (prev_cr if prev_cr is not None else 1.0),
            "Seyrelme Yok (Sermaye Kalitesi)": not bool(info.get("_demo_shares_diluted", False)),
            "Artan Brüt Marj / Devir Hızı": ((gm or 0) >= (prev_gm or 0)) and ((at or 0) >= (prev_at or 0)),
        }
        return sum(1 for v in details.values() if v), details

    return None, {}


def _compute_altman_z(info: dict[str, Any], financials: dict[str, pd.DataFrame], market_cap: float | None) -> tuple[float | None, str]:
    z: float | None = None
    bs = financials.get("balance_sheet")
    inc = financials.get("income_stmt")

    if isinstance(bs, pd.DataFrame) and isinstance(inc, pd.DataFrame) and not bs.empty and not inc.empty:
        ta = _find_row_val(bs, ("total assets", "toplam varlık", "toplam aktif"), 0)
        tl = _find_row_val(bs, ("total liabilities", "toplam yükümlülük"), 0)
        ca = _find_row_val(bs, ("current assets", "dönen varlık"), 0)
        cl = _find_row_val(bs, ("current liabilities", "kısa vadeli yükümlülük"), 0)
        re = _find_row_val(bs, ("retained earnings", "geçmiş yıllar kar"), 0) or 0.0
        ebit = _find_row_val(inc, ("ebit", "operating income", "esas faaliyet kar"), 0)
        rev = _find_row_val(inc, ("total revenue", "revenue", "satış gelir", "hasılat"), 0)
        if ta and ta > 0 and tl and tl > 0 and ca is not None and cl is not None and ebit is not None and rev is not None and market_cap:
            wc = ca - cl
            z = round(
                1.2 * (wc / ta)
                + 1.4 * (re / ta)
                + 3.3 * (ebit / ta)
                + 0.6 * (market_cap / tl)
                + 1.0 * (rev / ta),
                2,
            )

    if z is None and "_demo_altman_z" in info:
        z = _sf(info.get("_demo_altman_z"))

    if z is None:
        return None, "Veri Yetersiz"
    if z >= 2.99:
        return z, "Güvenli Bölge (Sağlam)"
    if z >= 1.81:
        return z, "Gri Bölge (İzlenmeli)"
    return z, "Riskli Bölge (Dikkat!)"


def analyze_fundamental(
    symbol: str,
    info: dict[str, Any],
    price: float,
    financials: dict[str, pd.DataFrame] | None = None,
    is_demo: bool = False,
) -> FundamentalReport:
    """Şirket temel verileri üzerinden kapsamlı temel analiz ve değerleme raporu üretir."""
    financials = financials or {}
    pe = _sf(info.get("trailingPE") or info.get("forwardPE"))
    pb = _sf(info.get("priceToBook"))
    ev_ebitda = _sf(info.get("enterpriseToEbitda"))
    roe = _pct(info.get("returnOnEquity"))
    roa = _pct(info.get("returnOnAssets"))
    net_margin = _pct(info.get("profitMargins"))
    gross_margin = _pct(info.get("grossMargins"))
    debt_equity = _ratio_debt_equity(info.get("debtToEquity"))
    current_ratio = _sf(info.get("currentRatio"))
    div_yield = _pct(info.get("dividendYield"))
    eps = _sf(info.get("trailingEps") or info.get("forwardEps"))
    bvps = _sf(info.get("bookValue"))
    rev_growth = _pct(info.get("revenueGrowth"))
    earn_growth = _pct(info.get("earningsGrowth"))
    fcf = _sf(info.get("freeCashflow"))
    market_cap = _sf(info.get("marketCap"))
    sector = str(info.get("sector") or "")
    is_bank = "bank" in sector.lower() or "finans" in sector.lower()

    if eps is None and pe and pe > 0 and price > 0:
        eps = round(price / pe, 2)
    if bvps is None and pb and pb > 0 and price > 0:
        bvps = round(price / pb, 2)

    peg = None
    if pe and pe > 0 and earn_growth and earn_growth > 0:
        peg = round(pe / earn_growth, 2)

    ratios: dict[str, float | None] = {
        "F/K (P/E)": round(pe, 2) if pe is not None else None,
        "PD/DD (P/B)": round(pb, 2) if pb is not None else None,
        "FD/FAVÖK": round(ev_ebitda, 2) if ev_ebitda is not None else None,
        "PEG": peg,
        "ROE (%)": roe,
        "ROA (%)": roa,
        "Net Kar Marjı (%)": net_margin,
        "Brüt Kar Marjı (%)": gross_margin,
        "Borç / Özkaynak": debt_equity,
        "Cari Oran": round(current_ratio, 2) if current_ratio is not None else None,
        "Temettü Verimi (%)": div_yield,
        "EPS (TL)": round(eps, 2) if eps is not None else None,
        "Defter Değeri/Pay (TL)": round(bvps, 2) if bvps is not None else None,
        "Ciro Büyümesi (%)": rev_growth,
        "Kar Büyümesi (%)": earn_growth,
    }

    # --- SKORLAMA BİLEŞENLERİ (0-100) ---
    strengths: list[str] = []
    red_flags: list[str] = []
    sub_scores: list[tuple[float, float]] = []  # (score, weight)

    # 1. Değerleme (F/K, PD/DD, FD/FAVÖK)
    if pe is not None:
        if 0 < pe <= 7:
            sub_scores.append((95, 1.5))
            strengths.append(f"Oldukça cazip F/K oranı ({pe:.1f}x)")
        elif 7 < pe <= 11:
            sub_scores.append((80, 1.5))
            strengths.append(f"Makul/ucuz F/K oranı ({pe:.1f}x)")
        elif 11 < pe <= 16:
            sub_scores.append((62, 1.5))
        elif 16 < pe <= 24:
            sub_scores.append((42, 1.5))
        else:
            sub_scores.append((20, 1.5))
            red_flags.append(f"Yüksek veya negatif F/K ({pe:.1f}x)" if pe > 0 else "Şirket zarar yazıyor (negatif F/K)")
    else:
        if eps is not None and eps <= 0:
            sub_scores.append((15, 1.5))
            red_flags.append("Negatif hisse başı kar (zarar)")

    if pb is not None:
        if 0 < pb <= 1.0:
            sub_scores.append((92, 1.2))
            strengths.append(f"Defter değerinin altında/civarında fiyatlanıyor (PD/DD {pb:.2f}x)")
        elif 1.0 < pb <= 1.8:
            sub_scores.append((76, 1.2))
        elif 1.8 < pb <= 3.0:
            sub_scores.append((58, 1.2))
        elif 3.0 < pb <= 5.0:
            sub_scores.append((40, 1.2))
        else:
            sub_scores.append((22, 1.2))
            red_flags.append(f"Yüksek PD/DD çarpanı ({pb:.2f}x)")

    if ev_ebitda is not None and not is_bank:
        if 0 < ev_ebitda <= 6:
            sub_scores.append((92, 1.0))
            strengths.append(f"Güçlü FD/FAVÖK iskontosu ({ev_ebitda:.1f}x)")
        elif 6 < ev_ebitda <= 10:
            sub_scores.append((70, 1.0))
        elif 10 < ev_ebitda <= 15:
            sub_scores.append((48, 1.0))
        else:
            sub_scores.append((25, 1.0))
            red_flags.append(f"Pahalı FD/FAVÖK ({ev_ebitda:.1f}x)")

    # 2. Karlılık (ROE, Net Marj)
    if roe is not None:
        if roe >= 25:
            sub_scores.append((95, 1.5))
            strengths.append(f"Mükemmel özsermaye karlılığı (ROE %{roe:.1f})")
        elif roe >= 16:
            sub_scores.append((78, 1.5))
            strengths.append(f"Sağlıklı özsermaye karlılığı (ROE %{roe:.1f})")
        elif roe >= 10:
            sub_scores.append((58, 1.5))
        elif roe >= 0:
            sub_scores.append((36, 1.5))
            red_flags.append(f"Düşük ROE (%{roe:.1f})")
        else:
            sub_scores.append((10, 1.5))
            red_flags.append(f"Negatif ROE (%{roe:.1f})")

    if net_margin is not None:
        if net_margin >= 15:
            sub_scores.append((90, 1.0))
            strengths.append(f"Yüksek net kar marjı (%{net_margin:.1f})")
        elif net_margin >= 8:
            sub_scores.append((72, 1.0))
        elif net_margin >= 3:
            sub_scores.append((52, 1.0))
        elif net_margin >= 0:
            sub_scores.append((35, 1.0))
        else:
            sub_scores.append((12, 1.0))
            red_flags.append(f"Negatif net kar marjı (%{net_margin:.1f})")

    # 3. Bilanço Sağlığı
    if debt_equity is not None and not is_bank:
        if debt_equity <= 0.45:
            sub_scores.append((92, 1.1))
            strengths.append(f"Düşük borçluluk (Borç/Özkaynak {debt_equity:.2f}x)")
        elif debt_equity <= 0.85:
            sub_scores.append((70, 1.1))
        elif debt_equity <= 1.25:
            sub_scores.append((45, 1.1))
        else:
            sub_scores.append((20, 1.1))
            red_flags.append(f"Yüksek kaldıraç riski (Borç/Özkaynak {debt_equity:.2f}x)")

    if current_ratio is not None and not is_bank:
        if current_ratio >= 1.5:
            sub_scores.append((90, 0.9))
            strengths.append(f"Rahat kısa vadeli likidite (Cari Oran {current_ratio:.2f})")
        elif current_ratio >= 1.15:
            sub_scores.append((70, 0.9))
        elif current_ratio >= 0.95:
            sub_scores.append((48, 0.9))
        else:
            sub_scores.append((20, 0.9))
            red_flags.append(f"Düşük cari oran ({current_ratio:.2f}) — likidite takibi şart")

    # 4. Büyüme & Temettü & Nakit Akışı
    if earn_growth is not None:
        if earn_growth >= 20:
            sub_scores.append((90, 1.0))
            strengths.append(f"Güçlü kar büyümesi (%{earn_growth:.1f})")
        elif earn_growth >= 5:
            sub_scores.append((68, 1.0))
        elif earn_growth >= -5:
            sub_scores.append((48, 1.0))
        else:
            sub_scores.append((22, 1.0))
            red_flags.append(f"Kar daralması (%{earn_growth:.1f})")

    if div_yield is not None and div_yield >= 3.0:
        sub_scores.append((88 if div_yield >= 5 else 75, 0.7))
        strengths.append(f"Cazip temettü verimi (%{div_yield:.1f})")

    if fcf is not None:
        if fcf > 0:
            sub_scores.append((80, 0.8))
        else:
            sub_scores.append((28, 0.8))
            red_flags.append("Negatif serbest nakit akışı (FCF)")

    # Piotroski & Altman
    piotroski_score, piotroski_details = _compute_piotroski(info, financials)
    altman_z, altman_zone = _compute_altman_z(info, financials, market_cap)
    if piotroski_score is not None:
        sub_scores.append(((piotroski_score / 9.0) * 100.0, 1.1))
        if piotroski_score >= 7:
            strengths.append(f"Piotroski F-Score yüksek ({piotroski_score}/9)")
        elif piotroski_score <= 3:
            red_flags.append(f"Piotroski F-Score zayıf ({piotroski_score}/9)")

    if altman_z is not None and not is_bank:
        if altman_z >= 2.99:
            sub_scores.append((88, 0.7))
        elif altman_z >= 1.81:
            sub_scores.append((55, 0.7))
        else:
            sub_scores.append((18, 0.7))
            red_flags.append(f"Altman Z-Score riskli bölgede ({altman_z:.2f})")

    # Buffett Kalite Skoru (0-100)
    buffett_checks: list[tuple[bool, str]] = []
    if roe is not None:
        buffett_checks.append((roe >= 15, f"ROE ≥ %15 ({roe:.1f}%)"))
    if net_margin is not None:
        buffett_checks.append((net_margin >= 10, f"Net Marj ≥ %10 ({net_margin:.1f}%)"))
    if debt_equity is not None and not is_bank:
        buffett_checks.append((debt_equity <= 0.6, f"Borç/Özkaynak ≤ 0.6 ({debt_equity:.2f}x)"))
    if fcf is not None:
        buffett_checks.append((fcf > 0, "Pozitif Serbest Nakit Akışı"))
    if pe is not None:
        buffett_checks.append((0 < pe <= 15, f"Makul F/K ≤ 15 ({pe:.1f}x)"))
    buffett_score = (
        round((sum(1 for ok, _ in buffett_checks if ok) / len(buffett_checks)) * 100.0, 1)
        if buffett_checks
        else None
    )
    buffett_details = [f"{'✓' if ok else '✗'} {label}" for ok, label in buffett_checks]

    # --- DEĞERLEME MODELLERİ ---
    valuations: list[ValuationModelResult] = []
    if eps and eps > 0 and bvps and bvps > 0:
        graham = math.sqrt(22.5 * eps * bvps)
        upside = ((graham - price) / price) * 100.0 if price > 0 else None
        valuations.append(
            ValuationModelResult(
                model="Graham Sayısı",
                fair_value=round(graham, 2),
                upside_pct=round(upside, 1) if upside is not None else None,
                note="√(22.5 × EPS × BVPS) klasik değer yatırımı ölçütü",
            )
        )

    if eps and eps > 0:
        # Muhafazakar BIST F/K çarpanı (yüksek faiz ortamına duyarlı 10x baz)
        fair_pe_mult = 8.0 if is_bank else 11.0
        fv_pe = eps * fair_pe_mult
        upside = ((fv_pe - price) / price) * 100.0 if price > 0 else None
        valuations.append(
            ValuationModelResult(
                model=f"Hedef F/K ({fair_pe_mult:.0f}x)",
                fair_value=round(fv_pe, 2),
                upside_pct=round(upside, 1) if upside is not None else None,
                note="BIST muhafazakar sektör F/K çarpanına göre adil değer",
            )
        )

    if eps and eps > 0 and earn_growth and earn_growth > 4:
        # BIST faiz ortamına uyumlu muhafazakar büyüme çarpanı (tavan 14x)
        g = min(max(earn_growth, 5.0), 14.0)
        fv_lynch = eps * g
        upside = ((fv_lynch - price) / price) * 100.0 if price > 0 else None
        valuations.append(
            ValuationModelResult(
                model="Peter Lynch (Muhafazakar)",
                fair_value=round(fv_lynch, 2),
                upside_pct=round(upside, 1) if upside is not None else None,
                note=f"BIST uyarlamalı %{g:.1f} (tavan 14x) büyüme çarpanı ile adil değer",
            )
        )

    if bvps and bvps > 0 and roe and roe > 0:
        # Basit ROE/PD-DD yaklaşımı
        target_pb = max(0.7, min(3.5, roe / 12.0))
        fv_pb = bvps * target_pb
        upside = ((fv_pb - price) / price) * 100.0 if price > 0 else None
        valuations.append(
            ValuationModelResult(
                model=f"ROE Destekli PD/DD ({target_pb:.2f}x)",
                fair_value=round(fv_pb, 2),
                upside_pct=round(upside, 1) if upside is not None else None,
                note="Özsermaye karlılığına göre adil PD/DD çarpanı",
            )
        )

    fv_list = [v.fair_value for v in valuations if v.fair_value and v.fair_value > 0]
    consensus_fv = round(sum(fv_list) / len(fv_list), 2) if fv_list else None
    consensus_upside = round(((consensus_fv - price) / price) * 100.0, 1) if (consensus_fv and price > 0) else None

    if sub_scores:
        score = round(sum(s * w for s, w in sub_scores) / sum(w for _, w in sub_scores), 1)
    else:
        score = 50.0

    # Kalite notu
    if score >= 82:
        grade = "A+"
    elif score >= 74:
        grade = "A"
    elif score >= 65:
        grade = "B+"
    elif score >= 56:
        grade = "B"
    elif score >= 45:
        grade = "C"
    else:
        grade = "D"

    if consensus_upside is None:
        val_status = "Değerleme Verisi Sınırlı"
    elif consensus_upside >= 25:
        val_status = f"Güçlü İskontolu (+%{consensus_upside:.1f})"
    elif consensus_upside >= 8:
        val_status = f"Ilımlı İskontolu (+%{consensus_upside:.1f})"
    elif consensus_upside >= -10:
        val_status = f"Adil Değer Civarında (%{consensus_upside:+.1f})"
    else:
        val_status = f"Primli / Pahalı (%{consensus_upside:+.1f})"

    summary_tr = (
        f"{symbol} temel puanı {score:.1f}/100 (Kalite Notu: {grade}). "
        f"Değerleme: {val_status}."
        + (f" Piotroski F-Score: {piotroski_score}/9." if piotroski_score is not None else "")
        + (f" Buffett Kalite: {buffett_score:.0f}/100." if buffett_score is not None else "")
    )

    return FundamentalReport(
        symbol=symbol,
        score=score,
        quality_grade=grade,
        valuation_status=val_status,
        ratios=ratios,
        piotroski_score=piotroski_score,
        piotroski_details=piotroski_details,
        altman_z_score=altman_z,
        altman_zone=altman_zone,
        buffett_score=buffett_score,
        buffett_details=buffett_details,
        valuations=valuations,
        consensus_fair_value=consensus_fv,
        consensus_upside_pct=consensus_upside,
        strengths=strengths,
        red_flags=red_flags,
        summary_tr=summary_tr,
        is_demo=is_demo,
    )
