"""
Pydantic models for the two additive Set 3 QUANTITATIVE strategies:

* ``asymmetric_volatility_persistence``  (Quantitative -> Risk Management)
* ``fed_model_relative_valuation``       (Quantitative -> Asset Allocation /
                                          Relative Valuation)

Conventions follow the rest of the project (``CamelModel``: snake_case in
Python, camelCase JSON). Dates are ISO ``YYYY-MM-DD`` exchange dates (no time
zone); every ``*_pct`` value is in PERCENT units (5.0 means 5 %).
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from app.schemas.common import CamelModel

CalculationStatus = Literal["ok", "partial", "unavailable", "not_applicable", "error"]
AvailabilityStatus = Literal["available", "partial", "unavailable", "not_applicable"]

# ---------------------------------------------------------------------------
# Shared envelope
# ---------------------------------------------------------------------------


class DataAvailability(CamelModel):
    status: AvailabilityStatus
    message: str | None = None
    observations: int | None = None
    start_date: str | None = None
    end_date: str | None = None
    # component name -> "available" | "unavailable: <reason>" | ...
    components: dict[str, str] = {}


class Interpretation(CamelModel):
    summary: str
    points: list[str] = []
    classification: str | None = None
    disclaimer: str = (
        "Analytical description of historical data only - not a trading signal "
        "or investment recommendation."
    )


class DatePoint(CamelModel):
    date: str
    value: float


class LabeledValue(CamelModel):
    label: str
    value: float


class StrategyEnvelope(CamelModel):
    """Fields every Set 3 strategy result carries."""

    strategy_id: str
    strategy_name: str
    category: Literal["quantitative"] = "quantitative"
    subcategory: str
    symbol: str
    description: str
    calculation_version: str
    interpretation: Interpretation | None = None
    data_availability: DataAvailability
    calculation_status: CalculationStatus
    error: str | None = None
    warnings: list[str] = []
    notes: list[str] = []


# ===========================================================================
# Strategy 1 - Asymmetric Volatility Persistence
# ===========================================================================

AVP_STRATEGY_ID = "asymmetric_volatility_persistence"


class AsymmetricVolatilityParams(CamelModel):
    """Validated request parameters (query-string driven)."""

    return_type: Literal["log", "simple"] = "log"
    # Calendar-day window ending at the newest price; None = all stored history.
    lookback_days: int | None = Field(None, ge=90, le=36_500)
    vol_window: int = Field(21, ge=2, le=252)
    acf_max_lag: int = Field(20, ge=1, le=100)
    shock_horizon: int = Field(5, ge=1, le=60)
    shock_threshold_sigma: float = Field(0.0, ge=0.0, le=3.0)
    annualization_factor: int = Field(252, ge=1, le=366)
    garch_enabled: bool = True
    garch_model: Literal["garch", "gjr"] = "gjr"
    garch_max_observations: int = Field(2500, ge=250, le=6000)
    series_points: int = Field(500, ge=10, le=5000)
    chart_max_points: int = Field(400, ge=10, le=2000)

    @model_validator(mode="after")
    def _cross_checks(self) -> "AsymmetricVolatilityParams":
        if self.vol_window > 1 and self.acf_max_lag >= 10 * self.vol_window:
            raise ValueError("acf_max_lag is unreasonably large relative to vol_window")
        return self


class ReturnSummary(CamelModel):
    return_type: str
    observations: int
    start_date: str
    end_date: str
    mean_daily_return_pct: float
    daily_volatility_pct: float
    historical_volatility_annualized_pct: float
    annualization_factor: int
    mean_squared_return_pct2: float
    max_squared_return_pct2: float


class RollingVolatilitySummary(CamelModel):
    window: int
    current_pct: float | None = None
    mean_pct: float | None = None
    min_pct: float | None = None
    max_pct: float | None = None
    current_percentile: float | None = None


class AcfPoint(CamelModel):
    lag: int
    acf: float
    significant: bool


class LjungBoxResult(CamelModel):
    lags: int
    statistic: float
    p_value: float
    reject_no_autocorrelation_5pct: bool


class AutocorrelationBlock(CamelModel):
    series: str = "squared_returns"
    max_lag: int
    confidence_band: float
    values: list[AcfPoint]


class PersistenceBlock(CamelModel):
    lag1_acf: float
    mean_acf: float
    significant_lags: int
    ljung_box: LjungBoxResult
    ar1_coefficient: float | None = None
    ar1_half_life_days: float | None = None
    clustering: Literal["significant_clustering", "no_significant_clustering"]


class ShockClassStatsModel(CamelModel):
    count: int
    mean_return_pct: float | None = None
    next_day_volatility_annualized_pct: float | None = None
    forward_volatility_annualized_pct: float | None = None
    sufficient_observations: bool


class PersistenceRegression(CamelModel):
    persistence_after_non_negative_day: float | None = None
    persistence_after_negative_shock: float | None = None
    difference: float | None = None
    difference_t_statistic: float | None = None
    significant_at_5pct: bool | None = None
    observations: int = 0


class LeveragePoint(CamelModel):
    lag: int
    correlation: float | None = None


class AsymmetryBlock(CamelModel):
    shock_threshold_sigma: float
    horizon_days: int
    negative_shocks: ShockClassStatsModel
    positive_shocks: ShockClassStatsModel
    forward_volatility_ratio_negative_over_positive: float | None = None
    next_day_volatility_ratio_negative_over_positive: float | None = None
    persistence_regression: PersistenceRegression
    leverage_correlation: list[LeveragePoint]
    conclusion: Literal[
        "negative_shocks_followed_by_higher_volatility",
        "positive_shocks_followed_by_higher_volatility",
        "no_clear_asymmetry",
        "insufficient_data",
    ]
    conclusion_method: Literal["garch_lr_test", "persistence_regression"]
    conclusion_basis: str


class GarchParameters(CamelModel):
    omega: float
    alpha: float
    beta: float
    gamma: float | None = None


class LeverageLikelihoodRatio(CamelModel):
    statistic: float
    p_value: float
    significant_at_5pct: bool
    comparison_model: str = "garch"


class GarchBlock(CamelModel):
    status: Literal["available", "unavailable", "failed", "disabled"]
    message: str | None = None
    model: str | None = None
    estimation_method: str | None = None
    observations_used: int | None = None
    parameters: GarchParameters | None = None
    persistence: float | None = None
    half_life_days: float | None = None
    unconditional_volatility_annualized_pct: float | None = None
    current_conditional_volatility_annualized_pct: float | None = None
    log_likelihood: float | None = None
    aic: float | None = None
    bic: float | None = None
    converged: bool | None = None
    leverage_test: LeverageLikelihoodRatio | None = None


class AsymmetricVolatilityCalculatedValues(CamelModel):
    returns: ReturnSummary
    rolling_volatility: RollingVolatilitySummary
    autocorrelation: AutocorrelationBlock
    persistence: PersistenceBlock
    asymmetry: AsymmetryBlock
    garch: GarchBlock


class AsymmetricVolatilityHistoricalSeries(CamelModel):
    """Most recent ``series_points`` observations, one aligned array per field."""

    dates: list[str]
    returns_pct: list[float | None]
    squared_returns_pct2: list[float | None]
    rolling_volatility_pct: list[float | None]
    garch_conditional_volatility_pct: list[float | None]


class VolatilityChartPoint(CamelModel):
    date: str
    rolling_volatility_pct: float | None = None
    garch_volatility_pct: float | None = None


class AcfChartPoint(CamelModel):
    lag: int
    acf: float
    upper_band: float
    lower_band: float


class AsymmetryChartBar(CamelModel):
    label: str
    count: int
    forward_volatility_annualized_pct: float | None = None


class AsymmetricVolatilityChartData(CamelModel):
    """Full-history, down-sampled series for charts."""

    volatility: list[VolatilityChartPoint]
    autocorrelation: list[AcfChartPoint]
    shock_asymmetry: list[AsymmetryChartBar]
    leverage_correlation: list[LeveragePoint]


class AsymmetricVolatilityResult(StrategyEnvelope):
    parameters: AsymmetricVolatilityParams
    calculated_values: AsymmetricVolatilityCalculatedValues | None = None
    historical_series: AsymmetricVolatilityHistoricalSeries | None = None
    chart_data: AsymmetricVolatilityChartData | None = None


# ===========================================================================
# Strategy 2 - Fed Model Relative Valuation
# ===========================================================================

FED_STRATEGY_ID = "fed_model_relative_valuation"


class FedModelParams(CamelModel):
    lookback_years: int = Field(5, ge=1, le=40)
    pe_basis: Literal["trailing", "forward"] = "trailing"
    # |spread| below this many percentage points is reported as "approximately equal"
    neutral_band_pct: float = Field(0.25, ge=0.0, le=5.0)
    chart_max_points: int = Field(400, ge=10, le=2000)
    include_granger: bool = True


class TreasuryStats(CamelModel):
    lookback_years: int
    observations: int
    start_date: str
    end_date: str
    min_pct: float
    max_pct: float
    mean_pct: float
    current_percentile: float


class GrangerBlock(CamelModel):
    status: Literal["available", "unavailable"]
    message: str


class FedModelCalculatedValues(CamelModel):
    pe_ratio: float
    pe_basis: str
    earnings_yield_pct: float
    earnings_yield_source: str
    earnings_yield_as_of: str
    earnings_yield_is_proxy: bool
    treasury_yield_pct: float
    treasury_yield_as_of: str
    treasury_yield_source: str
    fed_model_spread_pct: float
    date_alignment_days: int
    neutral_band_pct: float
    relative_valuation: Literal[
        "equities_relatively_more_attractive",
        "bonds_relatively_more_attractive",
        "approximately_equal",
    ]
    treasury_stats: TreasuryStats | None = None
    granger_causality: GrangerBlock | None = None


class FedModelHistoricalSeries(CamelModel):
    """Only REAL observations are listed; nothing is back-filled or estimated."""

    earnings_yield: list[DatePoint] = []
    treasury_yield: list[DatePoint] = []
    fed_model_spread: list[DatePoint] = []
    earnings_yield_history_available: bool = False
    earnings_yield_history_note: str | None = None


class FedModelChartPoint(CamelModel):
    date: str
    earnings_yield_pct: float | None = None
    treasury_yield_pct: float | None = None
    fed_model_spread_pct: float | None = None


class FedModelChartData(CamelModel):
    series: list[FedModelChartPoint]
    latest_comparison: list[LabeledValue]  # earnings yield / treasury yield / spread


class FedModelResult(StrategyEnvelope):
    parameters: FedModelParams
    calculated_values: FedModelCalculatedValues | None = None
    historical_series: FedModelHistoricalSeries | None = None
    chart_data: FedModelChartData | None = None


# ===========================================================================
# Compound Growth Calculator (a financial PROJECTION utility, not a trading
# strategy and not tied to any symbol)
#   GET /api/etfs/quantitative_set3/compound_growth
# ===========================================================================

COMPOUND_GROWTH_ID = "compound_growth_calculator"

CompoundingFrequency = Literal["annual", "semi_annual", "quarterly", "monthly", "daily"]
ContributionFrequency = Literal["annual", "semi_annual", "quarterly", "monthly"]
ContributionTiming = Literal["end", "start"]
TargetStatus = Literal["no_target", "already_reached", "reached", "reached_after_duration", "not_reachable"]

COMPOUNDING_PER_YEAR = {"annual": 1, "semi_annual": 2, "quarterly": 4, "monthly": 12, "daily": 365}
CONTRIBUTIONS_PER_YEAR = {"annual": 1, "semi_annual": 2, "quarterly": 4, "monthly": 12}
MAX_PROJECTION_YEARS = 100
MAX_COMPARE_SCENARIOS = 5


class CompoundGrowthParams(CamelModel):
    """Validated inputs (built from query parameters by the router). Percent units: 7 = 7 %."""

    initial_investment: float = Field(0.0, ge=0, le=1e12)
    # Optional goal; ``None`` = no target.
    target_amount: float | None = Field(None, gt=0, le=1e13)
    annual_return: float = Field(7.0, gt=-100, le=100, description="Expected annual return, nominal, in percent")
    # Total contributed per year, split evenly over the contribution frequency.
    annual_contribution: float = Field(0.0, ge=0, le=1e11)
    years: int = Field(10, ge=1, le=MAX_PROJECTION_YEARS)
    contribution_frequency: ContributionFrequency = "annual"
    compounding_frequency: CompoundingFrequency = "annual"
    contribution_timing: ContributionTiming = "end"
    # Extra annual returns (percent) to compare against ``annual_return``.
    compare_returns: list[float] = Field(default_factory=list, max_length=MAX_COMPARE_SCENARIOS)

    @model_validator(mode="after")
    def _check(self) -> "CompoundGrowthParams":
        for r in self.compare_returns:
            if not (-100 < r <= 100):
                raise ValueError("compare_returns values must be greater than -100 and at most 100")
        return self


class YearlyBalance(CamelModel):
    year: int
    start_balance: float
    contributions: float  # contributed during this year
    growth: float  # investment growth during this year
    end_balance: float
    cumulative_contributions: float  # initial investment + all contributions so far
    cumulative_growth: float
    growth_share_pct: float | None = None  # growth as % of the end balance


class CompoundGrowthSummary(CamelModel):
    initial_investment: float
    additional_contributions: float
    total_contributions: float  # initial + additional
    final_value: float
    total_growth: float
    growth_share_pct: float | None = None  # growth as % of the final value
    growth_to_contribution_ratio: float | None = None  # growth / total contributions
    effective_annual_return_pct: float


class TargetAnalysis(CamelModel):
    target_amount: float | None = None
    status: TargetStatus
    # Time to the first period boundary at which the balance reaches the target
    # (null when it is not reachable within ``maxProjectionYears``).
    years_required: float | None = None
    reached_within_duration: bool | None = None
    balance_at_end_of_duration: float
    shortfall_at_end_of_duration: float | None = None
    message: str


class ScenarioResult(CamelModel):
    annual_return_pct: float
    final_value: float
    total_contributions: float
    total_growth: float
    years_required_for_target: float | None = None
    target_status: TargetStatus


class CompoundGrowthResult(CamelModel):
    # Same identity fields as every Set 3 quantitative strategy. ``symbol`` is None: the
    # calculation does not depend on any ETF (the symbol in the URL is only the route key).
    strategy_id: str = COMPOUND_GROWTH_ID
    strategy_name: str = "Compound Growth Calculator"
    symbol: str | None = None
    calculation_status: Literal["ok"] = "ok"
    calculator_id: str = COMPOUND_GROWTH_ID
    name: str = "Compound Growth Calculator"
    category: Literal["quantitative"] = "quantitative"
    subcategory: str = "Financial Projection"
    calculation_version: str
    parameters: CompoundGrowthParams
    summary: CompoundGrowthSummary
    target: TargetAnalysis
    yearly_balances: list[YearlyBalance]
    scenarios: list[ScenarioResult] = []
    max_projection_years: int = MAX_PROJECTION_YEARS
    assumptions: list[str] = []
    warnings: list[str] = []
    disclaimer: str = (
        "Hypothetical projection from the inputs supplied; investment returns are not guaranteed "
        "and real returns vary from year to year. Not investment advice."
    )


# ===========================================================================
# Short Iron Condor (Quantitative -> Options Strategies, internal subtype
# ``options_based``; NOT a new frontend category)
#   GET /api/etfs/{symbol}/strategies/quantitative_set3?strategies=short_iron_condor&ic_*
# ===========================================================================

SHORT_IRON_CONDOR_ID = "short_iron_condor"

IronCondorPricing = Literal["natural", "mid"]
IronCondorDataBasis = Literal["theoretical_user_inputs", "market_quotes", "mixed"]
IronCondorLegName = Literal["long_put", "short_put", "short_call", "long_call"]


class ShortIronCondorParams(CamelModel):
    """Validated ``ic_*`` query parameters.

    All four strikes AND all four premiums given -> a purely THEORETICAL calculation
    (no network). Otherwise the missing strikes are selected, and the missing premiums
    are read, from the real yfinance option chain; nothing is ever estimated.
    """

    expiration: str | None = None  # YYYY-MM-DD; default: first listed expiry >= target_dte
    underlying_price: float | None = Field(None, gt=0, le=1e7)
    long_put_strike: float | None = Field(None, gt=0, le=1e7)
    short_put_strike: float | None = Field(None, gt=0, le=1e7)
    short_call_strike: float | None = Field(None, gt=0, le=1e7)
    long_call_strike: float | None = Field(None, gt=0, le=1e7)
    long_put_premium: float | None = Field(None, ge=0, le=1e7)
    short_put_premium: float | None = Field(None, ge=0, le=1e7)
    short_call_premium: float | None = Field(None, ge=0, le=1e7)
    long_call_premium: float | None = Field(None, ge=0, le=1e7)
    contracts: int = Field(1, ge=1, le=100_000)
    multiplier: int = Field(100, ge=1, le=10_000)
    pricing: IronCondorPricing = "natural"
    target_dte: int = Field(30, ge=1, le=730)
    short_distance_pct: float = Field(5.0, gt=0, le=50)
    wing_width: float | None = Field(None, gt=0, le=1e6)
    payoff_points: int = Field(41, ge=5, le=401)

    @model_validator(mode="after")
    def _check(self) -> "ShortIronCondorParams":
        if self.expiration is not None:
            import datetime as _dt

            try:
                _dt.date.fromisoformat(self.expiration)
            except ValueError as exc:
                raise ValueError("expiration must be an ISO date (YYYY-MM-DD)") from exc
        strikes = (
            self.long_put_strike, self.short_put_strike,
            self.short_call_strike, self.long_call_strike,
        )
        given = [s for s in strikes if s is not None]
        if given and len(given) != 4:
            raise ValueError(
                "supply either all four strikes (long_put_strike, short_put_strike, "
                "short_call_strike, long_call_strike) or none of them"
            )
        if len(given) == 4:
            lp, sp, sc, lc = strikes
            if not (lp < sp < sc < lc):  # type: ignore[operator]
                raise ValueError(
                    "invalid strike ordering: require long_put_strike < short_put_strike "
                    "< short_call_strike < long_call_strike"
                )
        return self


class IronCondorLeg(CamelModel):
    leg: IronCondorLegName
    action: Literal["buy", "sell"]
    option_type: Literal["put", "call"]
    strike: float
    premium: float | None = None  # per share; None = no usable quote
    premium_source: str  # user_supplied | market_bid | market_ask | market_mid | market_last
    bid: float | None = None
    ask: float | None = None
    last_price: float | None = None
    volume: int | None = None
    open_interest: int | None = None
    implied_volatility_pct: float | None = None
    quote_note: str | None = None


class IronCondorCalculatedValues(CamelModel):
    net_credit_per_share: float
    net_credit: float  # x multiplier x contracts
    is_net_credit: bool
    max_profit: float
    max_loss: float
    lower_breakeven: float
    upper_breakeven: float
    breakeven_range_width: float
    put_wing_width: float
    call_wing_width: float
    risk_reward_ratio: float | None = None  # max loss per 1 of max profit
    reward_risk_ratio: float | None = None  # max profit per 1 of max loss
    return_on_max_risk_pct: float | None = None
    max_profit_range: list[float]  # [short put strike, short call strike]
    lower_breakeven_distance_pct: float | None = None  # vs underlying
    upper_breakeven_distance_pct: float | None = None
    profit_loss_at_current_price: float | None = None
    contracts: int
    multiplier: int
    capital_at_risk: float


class IronCondorPayoffPoint(CamelModel):
    underlying_price: float
    profit_loss: float
    profit_loss_per_share: float
    return_on_max_risk_pct: float | None = None


class IronCondorScenario(CamelModel):
    label: str
    underlying_price: float
    profit_loss: float


class IronCondorContract(CamelModel):
    expiration: str | None = None
    days_to_expiration: int | None = None
    underlying_price: float | None = None
    underlying_price_source: str | None = None
    underlying_price_as_of: str | None = None
    contracts: int
    multiplier: int


class IronCondorDataQuality(CamelModel):
    data_basis: IronCondorDataBasis
    pricing_convention: str
    market_data_source: str | None = None
    retrieved_at: str | None = None
    theoretical_note: str


class ShortIronCondorResult(StrategyEnvelope):
    parameters: ShortIronCondorParams
    contract: IronCondorContract | None = None
    legs: list[IronCondorLeg] = []
    calculated_values: IronCondorCalculatedValues | None = None
    payoff_curve: list[IronCondorPayoffPoint] = []
    scenarios: list[IronCondorScenario] = []
    data_quality: IronCondorDataQuality | None = None
# ===========================================================================
# M2 Liquidity - Market Growth Divergence (Quantitative -> Macro / Liquidity)
#   GET /api/etfs/{symbol}/strategies/quantitative_set3?strategies=money_flow_divergence&mfd_*
#   Growth Divergence = M2 money-supply growth - S&P 500 growth (same period, percent points).
# ===========================================================================

MONEY_FLOW_DIVERGENCE_ID = "money_flow_divergence"
MFD_MAX_HISTORY_POINTS = 600

MfdSignal = Literal["liquidity_exceeds_market", "balanced", "market_exceeds_liquidity"]


class MoneyFlowDivergenceParams(CamelModel):
    """Validated ``mfd_*`` query parameters. Percent units: 5 = 5 percentage points."""

    # Growth window in months (12 = year over year; 3 = quarterly; 1 = month over month).
    growth_period_months: int = Field(12, ge=1, le=60)
    lookback_years: int = Field(10, ge=2, le=40)
    # |divergence| above this (percentage points) is classified as a signal; inside = "balanced".
    divergence_threshold_pct: float = Field(5.0, ge=0, le=100)
    # FRED series: M2SL = seasonally adjusted (default), M2NS = not seasonally adjusted.
    m2_series: Literal["M2SL", "M2NS"] = "M2SL"
    max_history_points: int = Field(240, ge=12, le=MFD_MAX_HISTORY_POINTS)


class MfdPoint(CamelModel):
    date: str  # month end, ISO
    m2_level: float | None = None
    sp500_level: float | None = None
    m2_growth_pct: float | None = None
    sp500_growth_pct: float | None = None
    divergence_pct: float | None = None  # M2 growth - S&P 500 growth
    signal: MfdSignal | None = None
    liquidity_exceeds_market: bool | None = None


class MfdCurrent(CamelModel):
    date: str
    m2_growth_pct: float
    sp500_growth_pct: float
    divergence_pct: float
    signal: MfdSignal
    liquidity_exceeds_market: bool
    divergence_percentile: float | None = None  # rank of the latest value within the history (0-100)
    divergence_zscore: float | None = None
    months_in_current_regime: int | None = None  # consecutive months with the same sign of divergence


class MfdEpisode(CamelModel):
    start: str
    end: str
    months: int
    peak_divergence_pct: float
    ongoing: bool


class MfdSummary(CamelModel):
    observations: int
    first_date: str
    last_date: str
    mean_divergence_pct: float | None = None
    median_divergence_pct: float | None = None
    max_divergence_pct: float | None = None
    min_divergence_pct: float | None = None
    months_liquidity_exceeds_market: int
    share_liquidity_exceeds_market_pct: float | None = None
    signal_counts: dict[str, int] = {}


class MfdEtfContext(CamelModel):
    """Selected-ETF growth over the SAME window, shown next to (never instead of) the S&P 500 benchmark."""

    symbol: str
    etf_growth_pct: float | None = None  # latest growth over ``growth_period_months`` (adjusted close)
    etf_minus_sp500_pct: float | None = None
    m2_minus_etf_pct: float | None = None
    as_of: str | None = None
    note: str


class MoneyFlowDivergenceResult(CamelModel):
    strategy_id: str = MONEY_FLOW_DIVERGENCE_ID
    strategy_name: str = "M2 Liquidity-Market Growth Divergence"
    symbol: str
    calculation_status: Literal["ok", "partial", "unavailable", "error"] = "ok"
    category: Literal["quantitative"] = "quantitative"
    subcategory: str = "Macro / Liquidity"
    description: str = (
        "Growth Divergence = M2 money-supply growth minus S&P 500 growth over the same window. "
        "A positive divergence means liquidity grew faster than the equity market."
    )
    calculation_version: str
    formula: str = "divergence = growth(M2, N months) - growth(S&P 500, N months)"
    parameters: MoneyFlowDivergenceParams
    data_availability: DataAvailability
    current: MfdCurrent | None = None
    summary: MfdSummary | None = None
    history: list[MfdPoint] = []
    episodes: list[MfdEpisode] = []
    etf_context: MfdEtfContext | None = None
    data_sources: dict[str, str] = {}
    assumptions: list[str] = []
    limitations: list[str] = []
    warnings: list[str] = []
    disclaimer: str = (
        "Descriptive macro-liquidity indicator based on historical data; not a prediction, "
        "trading signal or investment advice."
    )
