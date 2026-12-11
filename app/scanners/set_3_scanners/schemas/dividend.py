"""
Response models for the Dividend Stock Screener
(GET /api/scanners/quantitative_set3?scanner=dividend_stock_screener).

CamelModel: snake_case in Python, camelCase JSON. Every ``*_pct`` value is in
PERCENT units (4.0 means 4 %). A value that cannot be determined is ``null`` -
it is never replaced by 0.
"""

from __future__ import annotations

from typing import Literal

from app.scanners.set_3_scanners.schemas.quantitative import Pagination
from app.schemas.common import CamelModel

SCANNER_ID = "dividend_stock_screener"

Sustainability = Literal["strong", "adequate", "weak", "at_risk", "unknown"]
CutRisk = Literal["low", "moderate", "high", "unknown"]
Frequency = Literal["monthly", "quarterly", "semi_annual", "annual", "irregular", "unknown"]
CalculationStatus = Literal["complete", "partial", "non_payer", "unavailable", "error"]
ComponentStatus = Literal["scored", "unavailable"]
Reliability = Literal["high", "medium", "low"]


class DividendPayment(CamelModel):
    ex_date: str
    amount: float


class AnnualDividend(CamelModel):
    year: int
    total: float
    payments: int


class DividendGrowth(CamelModel):
    cagr_pct: float | None = None
    latest_yoy_pct: float | None = None
    years_used: int = 0
    start_year: int | None = None
    end_year: int | None = None
    basis: str | None = None


class DividendConsistency(CamelModel):
    # Complete calendar years found in the available history (the current,
    # partial year is never counted).
    history_years_available: int = 0
    consecutive_payment_years: int = 0
    # Most recent consecutive years in which the annual total was not cut.
    years_without_cut: int = 0
    # Most recent consecutive years in which the annual total increased.
    years_of_growth: int = 0
    # True when the stored history may be shorter than the company's real one.
    coverage_limited: bool = False


class PaymentFrequency(CamelModel):
    label: Frequency = "unknown"
    payments_per_year: float | None = None
    last_payment_date: str | None = None
    last_payment_amount: float | None = None


class SustainabilityAssessment(CamelModel):
    classification: Sustainability = "unknown"
    eps_coverage: float | None = None  # trailing EPS / annual dividend
    points: int | None = None  # 0-100, None = could not be assessed
    factors: list[str] = []


class CutRiskAssessment(CamelModel):
    level: CutRisk = "unknown"
    points: int | None = None  # risk points, higher = riskier (0-100)
    factors: list[str] = []


class ScoreComponent(CamelModel):
    name: str
    earned: float | None = None
    max_points: float
    status: ComponentStatus
    detail: str | None = None


class DividendScore(CamelModel):
    # 0-100, normalised over the components that could be evaluated. None when the
    # stock pays no dividend or nothing could be evaluated.
    overall: float | None = None
    max_score: float = 100.0
    # Share of the 100 weighted points that had data (see `reliability`).
    coverage_pct: float = 0.0
    reliability: Reliability = "low"
    components: list[ScoreComponent] = []


class DividendDataAvailability(CamelModel):
    status: Literal["complete", "partial", "unavailable"] = "unavailable"
    source: str | None = None  # "database_snapshot" | "live_yfinance"
    fetched_at: str | None = None
    price_source: str | None = None
    missing_fields: list[str] = []
    messages: list[str] = []


class DividendStockResult(CamelModel):
    symbol: str
    company_name: str | None = None
    sector: str | None = None
    industry: str | None = None
    current_price: float | None = None
    pays_dividend: bool | None = None  # None = unknown (no data)
    dividend_yield_pct: float | None = None
    dividend_yield_basis: str | None = None
    annual_dividend: float | None = None
    annual_dividend_basis: str | None = None
    payout_ratio_pct: float | None = None
    payout_ratio_basis: str | None = None
    dividend_growth: DividendGrowth = DividendGrowth()
    consistency: DividendConsistency = DividendConsistency()
    frequency: PaymentFrequency = PaymentFrequency()
    history: list[DividendPayment] = []
    annual_totals: list[AnnualDividend] = []
    sustainability: SustainabilityAssessment = SustainabilityAssessment()
    cut_risk: CutRiskAssessment = CutRiskAssessment()
    score: DividendScore = DividendScore()
    rank: int | None = None
    data_availability: DividendDataAvailability = DividendDataAvailability()
    warnings: list[str] = []
    calculation_status: CalculationStatus
    error: str | None = None


class DividendFilters(CamelModel):
    min_yield: float | None = None
    max_payout_ratio: float | None = None
    min_dividend_growth: float | None = None
    min_consistency_years: int | None = None
    dividend_payers_only: bool = True
    sustainability: list[Sustainability] = []
    cut_risk: list[CutRisk] = []
    sector: str | None = None
    sort: Literal["score", "yield", "growth", "payout", "symbol"] = "score"
    # How many stocks were dropped by each active filter (a stock lacking the data a
    # filter needs is excluded and counted under that filter).
    excluded_by: dict[str, int] = {}


class DividendSummary(CamelModel):
    requested: int
    dividend_payers: int
    non_payers: int
    complete: int
    partial: int
    unavailable: int
    error: int
    source_counts: dict[str, int] = {}
    live_fallback_count: int = 0
    skipped_live_fallback: int = 0


class ScoreWeight(CamelModel):
    name: str
    max_points: float
    description: str


class DividendMethodology(CamelModel):
    version: str
    weights: list[ScoreWeight]
    definitions: list[str]


class DividendScreenerResponse(CamelModel):
    scanner_id: str = SCANNER_ID
    scanner_name: str = "Dividend Stock Screener"
    category: str = "quantitative"
    calculation_version: str
    as_of: str
    universe: str
    universe_label: str | None = None
    universe_size: int
    filters_applied: DividendFilters = DividendFilters()
    pagination: Pagination
    results: list[DividendStockResult]
    # Summary of the WHOLE scan (before filters / pagination).
    summary: DividendSummary
    methodology: DividendMethodology
    notes: list[str] = []
    data_updated_at: str | None = None
