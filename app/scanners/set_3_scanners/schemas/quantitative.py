"""
Request / response models for the Technical-Fundamental Composite Scoring
scanner (POST /api/scanners/quantitative_set3).

CamelModel: snake_case in Python, camelCase JSON; the request accepts either
spelling (``populate_by_name``).
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import Field, field_validator, model_validator

from app.schemas.common import CamelModel
from app.schemas.strategy import MagicFormulaRow

SCANNER_ID = "technical_fundamental_composite_scoring"
MAX_SYMBOLS = 100
_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,9}$")

ConditionStatus = Literal["passed", "failed", "unavailable", "not_meaningful"]
CalculationStatus = Literal["complete", "partial", "unavailable", "error"]
# Why a condition could not be evaluated (or "none" when it was):
#   missing            the input is absent (provider has no value / not enough history)
#   invalid            a value exists but is not a usable number (e.g. Yahoo's "Infinity")
#   not_applicable     valid value that "below threshold" cannot meaningfully test
#                      (negative forward P/E = negative earnings; negative equity)
#   calculation_failed enough data was supplied but the indicator is undefined (flat prices)
DataIssue = Literal["none", "missing", "invalid", "not_applicable", "calculation_failed"]


class ScannerRequest(CamelModel):
    symbols: list[str] = Field(default_factory=list, max_length=MAX_SYMBOLS)
    universe: str | None = Field(None, max_length=40)
    universe_limit: int = Field(25, ge=1, le=MAX_SYMBOLS)
    ma_period: int = Field(50, ge=2, le=400)
    rsi_period: int = Field(14, ge=2, le=100)
    rsi_upper_threshold: float = Field(70.0, gt=0, le=100)
    rsi_opportunity_threshold: float = Field(30.0, gt=0, lt=100)
    forward_pe_threshold: float = Field(20.0, gt=0, le=1000)
    debt_to_equity_threshold: float = Field(1.0, gt=0, le=100)
    use_cache: bool = True

    @field_validator("symbols", mode="before")
    @classmethod
    def _normalise_symbols(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            v = [s for s in v.split(",")]
        out: list[str] = []
        for raw in v:
            if not isinstance(raw, str):
                raise ValueError("symbols must be strings")
            s = raw.strip().upper()
            if not s:
                continue
            if not _SYMBOL_RE.match(s):
                raise ValueError(
                    f"Invalid symbol '{raw}': use 1-10 characters of A-Z, 0-9, '.', '-'"
                )
            if s not in out:
                out.append(s)
        return out

    @model_validator(mode="after")
    def _check(self) -> "ScannerRequest":
        if not self.symbols and not self.universe:
            raise ValueError("Provide at least one symbol in 'symbols' or a 'universe'")
        if self.rsi_opportunity_threshold >= self.rsi_upper_threshold:
            raise ValueError(
                "rsi_opportunity_threshold must be lower than rsi_upper_threshold"
            )
        return self


class ConditionResult(CamelModel):
    name: str
    rule: str
    threshold: float
    value: float | None = None
    status: ConditionStatus
    passed: bool | None = None  # None = not evaluated (missing data)
    score: int | None = None  # 1 / 0, or None when the condition was not evaluated
    message: str | None = None  # (unchanged) only set when the condition was not cleanly evaluated
    # Always set: plain-language reason this condition passed / failed / was not evaluated.
    explanation: str | None = None
    data_issue: DataIssue = "none"


class OpportunityFlag(CamelModel):
    """Separate analytical flag - it never adds a point to the 0-4 score."""

    name: str = "rsi_below_opportunity_threshold"
    threshold: float
    rsi: float | None = None
    flagged: bool | None = None  # None = RSI unavailable
    message: str | None = None


class IndividualScores(CamelModel):
    price_above_ma: int | None = None
    rsi_below_upper: int | None = None
    forward_pe_below_threshold: int | None = None
    debt_to_equity_below_threshold: int | None = None


class ScannerDataAvailability(CamelModel):
    price_history_observations: int = 0
    required_price_observations: int = 0
    price_history_available: bool = False
    forward_pe_available: bool = False
    debt_to_equity_available: bool = False
    messages: list[str] = []
    # Where the inputs came from: "database_daily_prices" / "database_snapshot"
    # (PostgreSQL), "live_yfinance", or null when there was no input at all.
    price_source: str | None = None
    fundamentals_source: str | None = None
    fundamentals_as_of: str | None = None  # when the stored fundamentals were pulled from Yahoo
    # Inputs grouped by WHY they could not be used (names: moving_average,
    # rsi, forward_pe, debt_to_equity). Empty lists mean everything was usable.
    missing_inputs: list[str] = []
    invalid_inputs: list[str] = []
    not_applicable_inputs: list[str] = []
    failed_calculations: list[str] = []


class EffectiveParameters(CamelModel):
    ma_period: int
    rsi_period: int
    rsi_upper_threshold: float
    rsi_opportunity_threshold: float
    forward_pe_threshold: float
    debt_to_equity_threshold: float


class StockScoreResult(CamelModel):
    symbol: str
    as_of_date: str | None = None
    current_price: float | None = None
    moving_average: float | None = None
    rsi: float | None = None
    forward_pe: float | None = None
    debt_to_equity: float | None = None
    debt_to_equity_provider_value: float | None = None
    price_above_ma: ConditionResult | None = None
    rsi_below_upper: ConditionResult | None = None
    forward_pe_below_threshold: ConditionResult | None = None
    debt_to_equity_below_threshold: ConditionResult | None = None
    individual_scores: IndividualScores = IndividualScores()
    total_score: int | None = None
    max_score: int = 4
    evaluated_conditions: int = 0
    score_complete: bool = False
    rsi_opportunity: OpportunityFlag | None = None
    data_availability: ScannerDataAvailability = ScannerDataAvailability()
    calculation_status: CalculationStatus
    error: str | None = None


class ScanSummary(CamelModel):
    requested: int
    complete: int
    partial: int
    unavailable: int
    error: int
    score_distribution: dict[str, int] = {}
    rsi_opportunity_count: int = 0
    # How many symbols' prices / fundamentals came from each source.
    price_source_counts: dict[str, int] = {}
    fundamentals_source_counts: dict[str, int] = {}


class ScannerResponse(CamelModel):
    scanner_id: str = SCANNER_ID
    scanner_name: str = "Technical-Fundamental Composite Scoring"
    category: str = "quantitative"
    calculation_version: str
    as_of: str  # request date, UTC
    parameters: EffectiveParameters
    universe: str | None = None
    results: list[StockScoreResult]
    summary: ScanSummary
    notes: list[str] = []


# ===========================================================================
# GET /api/scanners/quantitative_set3 (scanner=technical_fundamental_composite_scoring)
#   (automatic, CANSLIM-style universe scan - no request body, no symbol list)
#
# The per-stock scoring models above are reused UNCHANGED. ``RankedStockScore``
# only ADDS presentation fields (company name, rank, classification and the
# technical / fundamental sub-scores) on top of ``StockScoreResult``; the
# scoring formulas live in services/scoring_service.py and are not touched.
# ===========================================================================

Classification = Literal["strong", "favorable", "mixed", "weak", "poor", "unscored"]


class GroupScore(CamelModel):
    """Sub-score of one family of conditions (technical or fundamental)."""

    score: int | None = None  # None = none of the group's conditions could be evaluated
    max_score: int = 2
    evaluated_conditions: int = 0
    # condition name -> 1 / 0 / None (None = not evaluated); same values as individualScores
    breakdown: dict[str, int | None] = {}


class RankedStockScore(StockScoreResult):
    company_name: str | None = None
    sector: str | None = None
    industry: str | None = None
    # Competition ranking on total_score (ties share a rank); None = not scored.
    rank: int | None = None
    classification: Classification = "unscored"
    technical_score: GroupScore = GroupScore()
    fundamental_score: GroupScore = GroupScore()


class CompositeFilters(CamelModel):
    min_score: int | None = None
    only_complete: bool = False
    sector: str | None = None
    industry: str | None = None
    sort: Literal["rank", "symbol"] = "rank"


class Pagination(CamelModel):
    total: int  # matches after filters
    limit: int
    offset: int
    returned: int
    has_more: bool


class CompositeScanResponse(CamelModel):
    scanner_id: str = SCANNER_ID
    scanner_name: str = "Technical-Fundamental Composite Scoring"
    category: str = "quantitative"
    calculation_version: str
    as_of: str
    universe: str
    universe_label: str | None = None
    universe_size: int
    parameters: EffectiveParameters
    filters_applied: CompositeFilters = CompositeFilters()
    pagination: Pagination
    results: list[RankedStockScore]
    # Summary of the WHOLE scan (before filters / pagination).
    summary: ScanSummary
    notes: list[str] = []
    data_updated_at: str | None = None


# ---------------------------------------------------------------------------
# Greenblatt Magic Formula scanner (GET /api/scanners/quantitative_set3?scanner=greenblatt_magic_formula)
# One row per ranked stock (MagicFormulaRow - the existing Magic Formula row model).
# ---------------------------------------------------------------------------

GREENBLATT_SCANNER_ID = "greenblatt_magic_formula"


class GreenblattSummary(CamelModel):
    """Whole-universe totals (before filters / pagination)."""

    total_universe: int  # symbols retrieved from the stock universe
    evaluated: int  # successfully evaluated AND ranked
    excluded: int
    excluded_by_reason: dict[str, int] = {}
    ranked_total: int  # == evaluated; every ranked stock is returned across the pages


class GreenblattExcludedStock(CamelModel):
    symbol: str | None = None
    company_name: str | None = None
    sector: str | None = None
    reason: str | None = None
    warnings: list[str] = []


class GreenblattFilters(CamelModel):
    sector: str | None = None
    sort: str = "rank"


class GreenblattScanResponse(CamelModel):
    scanner_id: str = GREENBLATT_SCANNER_ID
    scanner_name: str = "Greenblatt Magic Formula"
    category: str = "quantitative"
    # complete = every universe member was ranked or deliberately excluded for a data/eligibility
    # reason; unavailable = nothing could be ranked (see unavailable_reasons)
    scan_status: Literal["complete", "unavailable"]
    unavailable_reasons: list[str] = []
    calculation_version: str
    as_of: str
    universe: str
    universe_label: str | None = None
    universe_size: int
    eligible_universe_definition: str | None = None
    summary: GreenblattSummary
    filters_applied: GreenblattFilters = GreenblattFilters()
    pagination: Pagination
    # Ranked stocks, best first. ``overall_position`` is the rank in the WHOLE evaluated universe
    # (never recomputed per page or per filter); ``combined_rank`` = earnings-yield rank + return-on-capital rank.
    results: list[MagicFormulaRow]
    excluded: list[GreenblattExcludedStock] = []
    methodology: list[str] = []
    notes: list[str] = []
    disclaimer: str | None = None
    data_updated_at: str | None = None
