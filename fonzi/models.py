"""Fonzi veri ve analiz modelleri (Pydantic v2)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

DataSourceType = Literal["borsapy", "yfinance", "demo"]
SignalLabel = Literal["GÜÇLÜ AL", "AL", "NÖTR", "SAT", "GÜÇLÜ SAT"]
VerdictLabel = Literal[
    "GÜÇLÜ ALIM ADAYI",
    "ALIM ADAYI",
    "NÖTR / İZLE",
    "ZAYIF / DİKKAT",
    "SATIŞ BASKISI",
]


class StockSnapshot(BaseModel):
    """Bir hissenin temel piyasa özeti."""

    symbol: str
    name: str = ""
    sector: str = "Bilinmiyor"
    industry: str = ""
    currency: str = "TRY"
    price: float = 0.0
    prev_close: float | None = None
    change_pct: float | None = None
    volume: float | None = None
    avg_volume: float | None = None
    market_cap: float | None = None
    high_52w: float | None = None
    low_52w: float | None = None
    beta: float | None = None
    source: DataSourceType = "borsapy"
    is_demo: bool = False
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class IndicatorVote(BaseModel):
    """Tekil teknik gösterge oyu."""

    name: str
    category: Literal["trend", "momentum", "volatility", "volume"]
    value: float | None = None
    signal: SignalLabel
    comment: str


class PivotLevels(BaseModel):
    """Klasik ve Fibonacci pivot destek/direnç seviyeleri."""

    pivot: float
    r1: float
    r2: float
    r3: float
    s1: float
    s2: float
    s3: float
    fib_r1: float
    fib_r2: float
    fib_s1: float
    fib_s2: float


class TradePlan(BaseModel):
    """Risk/getiri odaklı işlem planı (eğitim amaçlı)."""

    entry_low: float
    entry_high: float
    stop_loss: float
    target_1: float
    target_2: float
    target_3: float
    risk_reward_t1: float | None = None
    risk_reward_t2: float | None = None
    risk_pct: float | None = None
    atr_14: float | None = None
    suggested_position_pct: float | None = None


class TechnicalReport(BaseModel):
    """Kapsamlı teknik analiz raporu."""

    symbol: str
    last_price: float
    score: float = Field(ge=0, le=100)
    signal: SignalLabel
    trend_status: str
    volatility_status: str
    volume_status: str
    indicators: dict[str, float | str | None] = Field(default_factory=dict)
    votes: list[IndicatorVote] = Field(default_factory=list)
    buy_votes: int = 0
    neutral_votes: int = 0
    sell_votes: int = 0
    pivots: PivotLevels | None = None
    fibonacci_retracements: dict[str, float] = Field(default_factory=dict)
    support_levels: list[float] = Field(default_factory=list)
    resistance_levels: list[float] = Field(default_factory=list)
    trade_plan: TradePlan | None = None
    series: dict[str, list[Any]] = Field(default_factory=dict)
    summary_tr: str = ""
    is_demo: bool = False


class ValuationModelResult(BaseModel):
    """Tekil içsel değer / değerleme modeli çıktısı."""

    model: str
    fair_value: float | None = None
    upside_pct: float | None = None
    note: str = ""


class FundamentalReport(BaseModel):
    """Kapsamlı temel analiz raporu."""

    symbol: str
    score: float = Field(ge=0, le=100)
    quality_grade: str
    valuation_status: str
    ratios: dict[str, float | None] = Field(default_factory=dict)
    piotroski_score: int | None = Field(default=None, ge=0, le=9)
    piotroski_details: dict[str, bool] = Field(default_factory=dict)
    altman_z_score: float | None = None
    altman_zone: str = "Veri Yetersiz"
    buffett_score: float | None = None
    buffett_details: list[str] = Field(default_factory=list)
    valuations: list[ValuationModelResult] = Field(default_factory=list)
    consensus_fair_value: float | None = None
    consensus_upside_pct: float | None = None
    strengths: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)
    summary_tr: str = ""
    is_demo: bool = False


class MasterAnalysisReport(BaseModel):
    """Fonzi Borsa Üstadı birleşik rapor."""

    symbol: str
    snapshot: StockSnapshot
    composite_score: float = Field(ge=0, le=100)
    verdict: VerdictLabel
    confidence: str
    horizon: str
    technical: TechnicalReport
    fundamental: FundamentalReport
    analyst_summary: dict[str, Any] = Field(default_factory=dict)
    recent_news: list[dict[str, Any]] = Field(default_factory=list)
    bull_case: list[str] = Field(default_factory=list)
    bear_case: list[str] = Field(default_factory=list)
    ustad_commentary: str = ""
    kelly_fraction_pct: float | None = None
    is_demo: bool = False
    source: DataSourceType = "borsapy"
    disclaimer: str = ""
    generated_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class BacktestSummary(BaseModel):
    """Backtest performans özeti."""

    symbol: str
    strategy: str
    period: str
    initial_capital: float
    final_capital: float
    total_return_pct: float
    buy_hold_return_pct: float
    alpha_pct: float
    cagr_pct: float | None = None
    max_drawdown_pct: float
    sharpe_ratio: float | None = None
    sortino_ratio: float | None = None
    win_rate_pct: float
    profit_factor: float | None = None
    total_trades: int
    trades: list[dict[str, Any]] = Field(default_factory=list)
    equity_curve: list[dict[str, Any]] = Field(default_factory=list)
    is_demo: bool = False


class MacroSnapshot(BaseModel):
    """Makroekonomi ve piyasa özeti."""

    policy_rate: float | None = None
    risk_free_rate: float | None = None
    inflation_latest: dict[str, Any] = Field(default_factory=dict)
    fx: list[dict[str, Any]] = Field(default_factory=list)
    indices: list[dict[str, Any]] = Field(default_factory=list)
    crypto: list[dict[str, Any]] = Field(default_factory=list)
    calendar: list[dict[str, Any]] = Field(default_factory=list)
    is_demo: bool = False
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
