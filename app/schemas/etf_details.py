"""
Matches the frontend EtfDetails shape (constants/etf-details.ts) and the
Recharts PerformancePoint shape (constants/etf-performance-series.ts).
"""

from app.schemas.common import CamelModel
from app.schemas.etf_analysis import DatedMetric, EtfMetric, OptionsAnalysis


class Holding(CamelModel):
    name: str
    weight: float  # percent of fund, e.g. 6.9


class ConstituentHolding(CamelModel):
    """One row of the full portfolio (ETF Holdings & Constituents Explorer)."""

    etf_symbol: str
    etf_name: str | None = None
    symbol: str | None = None  # underlying ticker; null when it cannot be resolved (or not an equity)
    company_name: str | None = None
    weight_pct: float | None = None  # percent of net assets
    shares: float | None = None  # only when the filing reports a share count
    market_value: float | None = None  # USD
    reporting_date: str | None = None
    isin: str | None = None
    cusip: str | None = None
    asset_category: str | None = None
    country: str | None = None
    currency: str | None = None


class HoldingsExplorer(CamelModel):
    """Complete holdings (opt-in via ``include_holdings=true``); additive to ``holdings``."""

    status: str  # ok | partial | unavailable
    source: str | None = None  # sec_nport | yahoo_finance | static_registry
    source_url: str | None = None
    complete: bool = False  # false = only a top-N subset is available
    etf_symbol: str
    etf_name: str | None = None
    as_of: str | None = None  # fund reporting date of the portfolio
    filing_date: str | None = None
    total_holdings: int = 0
    total_weight_pct: float | None = None
    returned: int = 0
    limit: int = 0
    offset: int = 0
    has_more: bool = False
    warnings: list[str] = []
    data_updated_at: str | None = None
    holdings: list[ConstituentHolding] = []


class PerformanceStats(CamelModel):
    ytd: float
    one_year: float
    three_year: float
    five_year: float
    annualized: float


class RiskMetrics(CamelModel):
    risk_score: float  # rule-based 1-10
    volatility: float  # annualized, percent
    beta: float  # vs SPY
    sharpe_ratio: float
    max_drawdown: float = 0.0  # peak-to-trough decline, percent


class PerformancePoint(CamelModel):
    label: str
    value: float


# Chart series grouped by range, e.g. {"1M": [...], "3M": [...], ...}
PerformanceSeries = dict[str, list[PerformancePoint]]


class EtfDetails(CamelModel):
    # Snapshot-level fields
    symbol: str
    name: str
    category: str
    issuer: str
    price: float
    change_amount: float
    change_percent: float
    expense_ratio: float
    risk_level: str

    # Detail fields
    fund_objective: str
    fund_type: str
    asset_class: str
    inception_date: str
    aum: float
    dividend_yield: float
    holdings: list[Holding]
    performance_stats: PerformanceStats
    risk_metrics: RiskMetrics
    education: str
    related_symbols: list[str]

    # ETF Data Analysis (additive; all optional so older cached payloads still validate)
    high52_week: DatedMetric | None = None
    low52_week: DatedMetric | None = None
    average_volume30_day: EtfMetric | None = None
    average_volume90_day: EtfMetric | None = None
    aum_source: str | None = None  # where `aum` came from (registry vs live provider)
    dividend_yield_source: str | None = None
    options: OptionsAnalysis | None = None  # only with include_options=true
    data_notes: list[str] = []
    holdings_explorer: HoldingsExplorer | None = None  # only with include_holdings=true
