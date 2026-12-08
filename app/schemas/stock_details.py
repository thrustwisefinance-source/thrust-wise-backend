"""
Response shape for GET /api/scanners/stocks/{symbol} (single-stock details).

Deliberately separate from StockListItem/StockListResponse in
app.schemas.scanners (the lightweight listing, untouched): the listing stays
five fields per row, and this heavier payload is only ever built for ONE
symbol at a time.

Conventions (identical to the rest of the API: CamelModel -> camelCase JSON,
wrapped in ApiResponse {data, success, message}):

* Every metric is nullable. null means "the data provider / our database has
  no value" - never 0, never a guess. `dataAvailability` says, per section,
  exactly which fields are missing.
* Ratios that Yahoo reports as fractions stay fractions (0.25 == 25%):
  margins, ROE/ROA, growth rates, ownership %, payout ratio, dividend yield.
* `debtToEquity` is a RATIO (Yahoo's percentage / 100) so it is directly
  comparable with the Set 3 scanner's rule; the raw Yahoo value is returned
  next to it as `debtToEquityProviderValue`.
* Money values are in the stock's reporting/price currency (`currency` /
  `financialCurrency`), unscaled.
"""

from typing import Literal

from app.schemas.common import CamelModel

AvailabilityStatus = Literal["complete", "partial", "unavailable"]
RefreshStatus = Literal[
    "not_needed", "refreshed", "refresh_failed", "refresh_scheduled", "cooldown", "disabled"
]


class CompanyProfile(CamelModel):
    symbol: str
    company_name: str | None = None
    sector: str | None = None
    industry: str | None = None
    exchange: str | None = None
    country: str | None = None
    website: str | None = None
    # Full text of Yahoo's longBusinessSummary (the only company-description
    # field the provider has).
    description: str | None = None
    # Short excerpt (first sentences) DERIVED from `description` - not a
    # separate provider field.
    business_summary: str | None = None


class MarketData(CamelModel):
    current_price: float | None = None  # latest stored daily close (see priceSource / priceDate)
    previous_close: float | None = None
    price_date: str | None = None
    price_source: Literal["database_daily_prices", "provider_snapshot"] | None = None
    currency: str | None = None
    market_cap: float | None = None
    volume: int | None = None
    average_volume: float | None = None
    average_volume_window_days: int | None = None
    fifty_two_week_high: float | None = None
    fifty_two_week_low: float | None = None
    fifty_two_week_source: Literal["database_daily_prices", "provider_snapshot"] | None = None
    beta: float | None = None
    shares_outstanding: float | None = None
    float_shares: float | None = None


class ValuationMetrics(CamelModel):
    trailing_pe: float | None = None
    forward_pe: float | None = None
    price_to_book: float | None = None
    price_to_sales: float | None = None
    enterprise_value: float | None = None
    enterprise_value_to_ebitda: float | None = None
    peg_ratio: float | None = None
    peg_ratio_basis: Literal["forward", "trailing"] | None = None


class QuarterlyEarningsPoint(CamelModel):
    period: str  # report date, ISO
    eps_actual: float | None = None
    eps_estimate: float | None = None
    surprise_percent: float | None = None


class AnnualEarningsPoint(CamelModel):
    period: str | None = None  # fiscal-year-end date when known
    fiscal_year: int
    eps: float | None = None
    revenue: float | None = None
    net_income: float | None = None


class FinancialInformation(CamelModel):
    financial_currency: str | None = None
    revenue: float | None = None
    revenue_growth: float | None = None
    gross_profit: float | None = None
    operating_income: float | None = None
    operating_income_period: str | None = None
    net_income: float | None = None
    earnings_per_share: float | None = None
    earnings_growth: float | None = None
    quarterly_earnings_history: list[QuarterlyEarningsPoint] = []
    annual_earnings_history: list[AnnualEarningsPoint] = []


class Profitability(CamelModel):
    return_on_equity: float | None = None
    return_on_assets: float | None = None
    gross_margins: float | None = None
    operating_margins: float | None = None
    profit_margins: float | None = None


class BalanceSheet(CamelModel):
    total_assets: float | None = None
    total_liabilities: float | None = None
    balance_sheet_period: str | None = None
    total_debt: float | None = None
    total_cash: float | None = None
    debt_to_equity: float | None = None
    debt_to_equity_provider_value: float | None = None
    current_ratio: float | None = None
    quick_ratio: float | None = None


class OwnershipInformation(CamelModel):
    institutional_ownership: float | None = None
    insider_ownership: float | None = None
    # Yahoo's top-holders table length - a LOWER BOUND, not the true number
    # of institutional owners.
    institutional_holders_count: int | None = None
    shares_outstanding: float | None = None
    float_shares: float | None = None


class DividendPoint(CamelModel):
    ex_date: str
    amount: float


class DividendInformation(CamelModel):
    # True only with positive evidence (a dividend rate or history). null =
    # the provider reports none, which cannot tell "pays no dividend" from
    # "not available".
    pays_dividend: bool | None = None
    dividend_yield: float | None = None
    annual_dividend_rate: float | None = None
    payout_ratio: float | None = None
    ex_dividend_date: str | None = None
    last_dividend_value: float | None = None
    last_dividend_date: str | None = None
    dividend_history: list[DividendPoint] = []


class SectionAvailability(CamelModel):
    status: AvailabilityStatus
    available_fields: int
    total_fields: int
    missing_fields: list[str] = []
    source: str | None = None
    note: str | None = None


class DataAvailability(CamelModel):
    overall: AvailabilityStatus
    fundamentals_snapshot_available: bool
    price_history_available: bool
    sections: dict[str, SectionAvailability]
    notes: list[str] = []


class DataFreshness(CamelModel):
    fundamentals_fetched_at: str | None = None  # when WE last pulled from the provider
    fundamentals_as_of: str | None = None  # period the financial data covers
    price_date: str | None = None
    price_is_stale: bool | None = None
    is_stale: bool  # fundamentals older than ttlHours (or absent)
    ttl_hours: int
    refresh_status: RefreshStatus


class StockDetailsResponse(CamelModel):
    symbol: str
    universe: str | None = None
    provider: str
    last_updated: str | None = None
    freshness: DataFreshness
    data_availability: DataAvailability
    company_profile: CompanyProfile
    market_data: MarketData
    valuation_metrics: ValuationMetrics
    financial_information: FinancialInformation
    profitability: Profitability
    balance_sheet: BalanceSheet
    ownership: OwnershipInformation
    dividends: DividendInformation
