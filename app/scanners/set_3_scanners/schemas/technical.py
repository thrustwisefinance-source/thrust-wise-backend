"""Response models for the Technical Set 3 scanners (GET /api/scanners/technical_set3)."""

from __future__ import annotations

from typing import Literal

from app.scanners.set_3_scanners.schemas.quantitative import Pagination
from app.schemas.common import CamelModel

DAILY_PRICE_MOMENTUM_ID = "daily_price_momentum"
MA_CROSSOVER_ID = "moving_average_crossover"

MomentumClass = Literal["positive", "negative", "neutral"]
CrossoverSignal = Literal["bullish", "bearish"]


class TechnicalFilters(CamelModel):
    sector: str | None = None
    classification: str | None = None
    signal: str | None = None
    sort: str


class MomentumRow(CamelModel):
    symbol: str
    company_name: str | None = None
    sector: str | None = None
    price: float  # latest price (adjusted close)
    previous_price: float  # price `lookback_days` bars earlier
    price_date: str
    previous_price_date: str
    change: float
    change_pct: float
    classification: MomentumClass
    lookback_days: int
    threshold_pct: float  # the threshold that was crossed (signed); 0 for neutral


class CrossoverRow(CamelModel):
    symbol: str
    company_name: str | None = None
    sector: str | None = None
    price: float
    price_date: str
    signal: CrossoverSignal
    crossover_date: str
    bars_since_crossover: int
    fast_ma: float
    slow_ma: float
    previous_fast_ma: float
    previous_slow_ma: float
    spread_pct: float  # (fast - slow) / slow * 100 on the latest bar
    fast_period: int
    slow_period: int
    ma_type: str


class TechnicalSummary(CamelModel):
    universe_size: int
    evaluated: int  # stocks with enough, fresh price history
    matched: int  # before sector / classification filters
    insufficient_history: int
    stale: int
    error: int
    positive: int = 0
    negative: int = 0
    bullish: int = 0
    bearish: int = 0


class TechnicalScanResponse(CamelModel):
    scanner: str
    scanner_name: str
    calculation_version: str
    as_of: str | None = None  # newest price date seen in the universe
    universe: str
    universe_label: str
    universe_size: int
    parameters: dict
    filters_applied: TechnicalFilters
    pagination: Pagination
    results: list[MomentumRow] | list[CrossoverRow]
    summary: TechnicalSummary
    methodology: list[str]
    notes: list[str] = []
    data_updated_at: str | None = None
