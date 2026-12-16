"""
Set 3 request / response models.

Follows the existing conventions (app.schemas.common.CamelModel -> camelCase
JSON, wrapped by ApiResponse[T] in the router). Nothing in the existing
schema modules is modified.

Adding a strategy
-----------------
1. Add its response model here.
2. Add ONE field to the matching ``<Category>Set3Strategies`` model below
   (field name == the strategy's registry key).
"""

from __future__ import annotations

import datetime
import re
from typing import Literal

from pydantic import Field, model_validator

from app.schemas.common import CamelModel

# ---------------------------------------------------------------------------
# Request: Randomized Investment Simulation parameters
# ---------------------------------------------------------------------------

_SYMBOL_RE = re.compile(r"^[A-Z0-9.\-]{1,10}$")
PROBABILITY_TOLERANCE = 1e-9


class RandomizedSimulationParams(CamelModel):
    """Validated parameters (built from query params by the router)."""

    initial_capital: float = Field(10_000.0, gt=0, le=1e12)
    start_date: datetime.date | None = None
    end_date: datetime.date | None = None
    # Daily action: BUY with p=buy_probability, SELL with p=sell_probability,
    # otherwise HOLD (p = 1 - buy - sell). Not silently renormalised: the sum
    # must be <= 1 so the stated probabilities are the ones actually used.
    buy_probability: float = Field(0.5, ge=0, le=1)
    sell_probability: float = Field(0.5, ge=0, le=1)
    # Upper bound on the share of CASH spent in one buy (the actual share is
    # drawn at random up to this bound).
    max_purchase_allocation_percent: float = Field(50.0, gt=0, le=100)
    # Upper bound on the share of HELD SHARES sold in one sell.
    max_sell_percent: float = Field(50.0, gt=0, le=100)
    iterations: int = Field(100, ge=1, le=1000)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)
    benchmark_symbol: str = "SPY"
    commission_percent: float = Field(0.05, ge=0, le=5)  # % of trade value
    commission_per_trade: float = Field(0.0, ge=0, le=1000)  # flat, per trade
    chart_max_points: int = Field(400, ge=10, le=2000)

    @model_validator(mode="after")
    def _validate(self) -> "RandomizedSimulationParams":
        total = self.buy_probability + self.sell_probability
        if total <= 0:
            raise ValueError(
                "buy_probability + sell_probability must be greater than 0"
            )
        if total > 1 + PROBABILITY_TOLERANCE:
            raise ValueError(
                "buy_probability + sell_probability must not exceed 1 "
                f"(got {total:.4f}); the remainder is the hold probability"
            )
        if (
            self.start_date is not None
            and self.end_date is not None
            and self.start_date > self.end_date
        ):
            raise ValueError("start_date must not be after end_date")
        symbol = self.benchmark_symbol.strip().upper()
        if not _SYMBOL_RE.match(symbol):
            raise ValueError("benchmark_symbol must be 1-10 chars of A-Z, 0-9, '.', '-'")
        self.benchmark_symbol = symbol
        return self


# ---------------------------------------------------------------------------
# Response: Randomized Investment Simulation
# ---------------------------------------------------------------------------


class RandomizedSimulationEffectiveParams(CamelModel):
    """Parameters actually used (defaults / seed resolved)."""

    initial_capital: float
    buy_probability: float
    sell_probability: float
    hold_probability: float
    max_purchase_allocation_percent: float
    max_sell_percent: float
    iterations: int
    seed_used: int
    seed_supplied: bool
    reproducible: bool
    benchmark_symbol: str
    commission_percent: float
    commission_per_trade: float
    price_basis: str
    execution_assumption: str


class RandomizedSimulationPeriod(CamelModel):
    start_date: str
    end_date: str
    trading_days: int
    years: float


class BuyAndHoldResult(CamelModel):
    """Buy & Hold over the SAME period, capital and cost model."""

    symbol: str
    initial_capital: float
    shares: int
    final_value: float
    total_return_percent: float
    annualized_return_percent: float | None = None
    max_drawdown_percent: float
    total_commission: float


class RandomizedSimulationAggregate(CamelModel):
    """Statistics ACROSS all simulation iterations."""

    iterations: int
    initial_capital: float
    average_final_value: float
    median_final_value: float
    average_return_percent: float
    median_return_percent: float
    best_return_percent: float
    worst_return_percent: float
    std_dev_return_percent: float
    average_annualized_return_percent: float | None = None
    median_annualized_return_percent: float | None = None
    average_max_drawdown_percent: float
    median_max_drawdown_percent: float
    worst_max_drawdown_percent: float
    average_trades: float
    percent_outperforming_buy_and_hold: float
    percent_outperforming_benchmark: float | None = None
    average_difference_vs_buy_and_hold_points: float
    median_difference_vs_buy_and_hold_points: float
    average_difference_vs_benchmark_points: float | None = None


class RandomizedSimulationIteration(CamelModel):
    """Result of ONE simulation run (own cash / share balance)."""

    iteration: int
    final_value: float
    final_cash: float
    final_shares: int
    total_return_percent: float
    annualized_return_percent: float | None = None
    max_drawdown_percent: float
    buy_trades: int
    sell_trades: int
    total_commission: float
    difference_vs_buy_and_hold_points: float
    beat_buy_and_hold: bool
    beat_benchmark: bool | None = None


class RandomizedSimulationChartPoint(CamelModel):
    """Portfolio value (in currency) at one date, for the frontend chart."""

    date: str
    buy_and_hold: float
    benchmark: float | None = None
    mean: float
    median: float
    p5: float
    p95: float
    best_iteration: float
    worst_iteration: float
    median_iteration: float


class RandomizedSimulationSamplePaths(CamelModel):
    """Which iteration the best / worst / median chart columns come from."""

    best_iteration: int
    worst_iteration: int
    median_iteration: int


class RandomizedInvestmentSimulation(CamelModel):
    name: str
    category: Literal["quantitative"] = "quantitative"
    symbol: str
    parameters: RandomizedSimulationEffectiveParams
    period: RandomizedSimulationPeriod
    buy_and_hold: BuyAndHoldResult
    benchmark: BuyAndHoldResult | None = None
    aggregate: RandomizedSimulationAggregate
    iteration_results: list[RandomizedSimulationIteration]
    sample_paths: RandomizedSimulationSamplePaths
    chart_data: list[RandomizedSimulationChartPoint]
    warnings: list[str] = []
    notes: list[str] = []


# ---------------------------------------------------------------------------
# Shared pieces for the article-based Set 3 strategies / models
#   rsi_macd_strategy                 (technical)
#   bayesian_return_risk_model        (quantitative)
#   statistical_control_chart_strategy(quantitative)
# Every result carries its own assumptions / limitations so the frontend can
# show "what was assumed" separately from "what was calculated".
# ---------------------------------------------------------------------------

ANALYTICAL_DISCLAIMER = (
    "Analytical description of historical data only - not a trading signal, "
    "an automated order or an investment recommendation. Past patterns do not "
    "predict future returns."
)


class Set3Interpretation(CamelModel):
    summary: str
    points: list[str] = []
    classification: str | None = None
    disclaimer: str = ANALYTICAL_DISCLAIMER


class Set3AnalysisBase(CamelModel):
    """Identity / explanation fields shared by the article-based results."""

    strategy_id: str
    name: str
    subcategory: str
    symbol: str
    description: str
    calculation_version: str
    # "partial" = some blocks could not be computed (reasons in warnings)
    calculation_status: Literal["ok", "partial"] = "ok"
    interpretation: Set3Interpretation | None = None
    assumptions: list[str] = []
    limitations: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []


# ---------------------------------------------------------------------------
# RSI-MACD Strategy (Technical)
# ---------------------------------------------------------------------------


class RsiMacdParams(CamelModel):
    """Validated parameters (built from query params by the router)."""

    rsi_period: int = Field(14, ge=2, le=100)
    rsi_oversold: float = Field(30.0, gt=0, lt=50)
    rsi_overbought: float = Field(70.0, gt=50, lt=100)
    macd_fast: int = Field(12, ge=2, le=100)
    macd_slow: int = Field(26, ge=3, le=250)
    macd_signal: int = Field(9, ge=2, le=100)
    # Most recent bars returned in chartData / signals.
    series_points: int = Field(250, ge=10, le=5000)

    @model_validator(mode="after")
    def _validate(self) -> "RsiMacdParams":
        if self.macd_fast >= self.macd_slow:
            raise ValueError("macd_fast must be smaller than macd_slow")
        if self.rsi_oversold >= self.rsi_overbought:
            raise ValueError("rsi_oversold must be smaller than rsi_overbought")
        return self


class RsiMacdParameters(CamelModel):
    """Parameters actually used + fixed methodology."""

    rsi_period: int
    rsi_oversold: float
    rsi_overbought: float
    macd_fast: int
    macd_slow: int
    macd_signal: int
    series_points: int
    price_basis: str
    rsi_method: str
    macd_method: str


class RsiMacdRules(CamelModel):
    buy: str
    sell: str
    none: str


class RsiMacdCondition(CamelModel):
    id: str
    label: str
    met: bool
    value: float
    threshold: float | None = None


class RsiMacdCurrent(CamelModel):
    date: str
    price: float
    rsi: float
    macd: float
    macd_signal: float
    histogram: float
    rsi_state: Literal["oversold", "overbought", "neutral"]
    macd_state: Literal["above_signal", "below_signal", "equal"]
    signal: Literal["buy", "sell", "none"]
    buy_conditions: list[RsiMacdCondition]
    sell_conditions: list[RsiMacdCondition]
    bars_since_last_buy: int | None = None
    bars_since_last_sell: int | None = None


class RsiMacdSignalEvent(CamelModel):
    """First bar of an episode in which a rule's conditions held."""

    date: str
    signal: Literal["buy", "sell"]
    price: float
    rsi: float
    macd: float
    macd_signal: float
    consecutive_bars: int


class RsiMacdSummary(CamelModel):
    bars_evaluated: int
    first_date: str
    last_date: str
    buy_signal_bars: int
    sell_signal_bars: int
    buy_episodes: int
    sell_episodes: int
    rsi_oversold_bars: int
    rsi_overbought_bars: int
    macd_above_signal_bars: int
    macd_below_signal_bars: int
    last_buy_date: str | None = None
    last_sell_date: str | None = None


class RsiMacdOutcome(CamelModel):
    """Descriptive forward price change after the first bar of each episode."""

    signal: Literal["buy", "sell"]
    horizon_bars: int
    observations: int
    mean_return_pct: float | None = None
    median_return_pct: float | None = None
    positive_share_pct: float | None = None


class RsiMacdChartPoint(CamelModel):
    date: str
    price: float
    rsi: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    histogram: float | None = None
    signal: Literal["buy", "sell"] | None = None


class RsiMacdResult(Set3AnalysisBase):
    category: Literal["technical"] = "technical"
    parameters: RsiMacdParameters
    rules: RsiMacdRules
    current: RsiMacdCurrent
    summary: RsiMacdSummary
    signals: list[RsiMacdSignalEvent]
    historical_outcomes: list[RsiMacdOutcome]
    chart_data: list[RsiMacdChartPoint]


# ---------------------------------------------------------------------------
# Moving Average Cross (Technical)
# ---------------------------------------------------------------------------

MA_CROSS_ID = "moving_average_cross"


class MaCrossParams(CamelModel):
    """Validated parameters (built from query params by the router)."""

    short_period: int = Field(60, ge=2, le=400)
    long_period: int = Field(200, ge=3, le=1000)
    ma_type: Literal["sma", "ema"] = "sma"
    # Most recent crossovers returned in ``crossovers``.
    max_signals: int = Field(50, ge=0, le=500)
    # Most recent bars returned in chartData.
    series_points: int = Field(250, ge=10, le=5000)

    @model_validator(mode="after")
    def _validate(self) -> "MaCrossParams":
        if self.short_period >= self.long_period:
            raise ValueError("short_period must be smaller than long_period")
        return self


class MaCrossParameters(CamelModel):
    short_period: int
    long_period: int
    ma_type: str
    max_signals: int
    series_points: int
    price_basis: str
    ma_method: str


class MaCrossEvent(CamelModel):
    date: str
    signal: Literal["bullish", "bearish"]
    price: float
    short_ma: float | None = None
    long_ma: float | None = None
    bars_since_previous_crossover: int | None = None


class MaCrossCurrent(CamelModel):
    date: str
    previous_date: str
    close: float
    short_ma: float
    long_ma: float
    previous_short_ma: float
    previous_long_ma: float
    spread: float  # short MA - long MA
    spread_pct: float  # spread as % of the long MA
    previous_spread: float
    # The CURRENT relationship between the two averages. It is NOT a crossover:
    # a crossover is only reported in ``latestCrossover`` / ``crossovers``.
    trend: Literal["bullish", "bearish", "neutral"]
    price_vs_short_ma_pct: float
    price_vs_long_ma_pct: float
    price_position: Literal["above_both", "between", "below_both"]
    crossover_on_latest_bar: bool
    bars_since_crossover: int | None = None


class MaCrossSummary(CamelModel):
    bars_evaluated: int
    first_date: str
    last_date: str
    bullish_crossovers: int
    bearish_crossovers: int
    bars_bullish: int
    bars_bearish: int


class MaCrossOutcome(CamelModel):
    signal: Literal["bullish", "bearish"]
    horizon_bars: int
    observations: int
    mean_return_pct: float | None = None
    median_return_pct: float | None = None
    positive_share_pct: float | None = None


class MaCrossChartPoint(CamelModel):
    date: str
    price: float
    short_ma: float | None = None
    long_ma: float | None = None
    signal: Literal["bullish", "bearish"] | None = None


class MaCrossResult(Set3AnalysisBase):
    category: Literal["technical"] = "technical"
    parameters: MaCrossParameters
    current: MaCrossCurrent
    latest_crossover: MaCrossEvent | None = None
    crossovers: list[MaCrossEvent]
    summary: MaCrossSummary
    historical_outcomes: list[MaCrossOutcome]
    chart_data: list[MaCrossChartPoint]


# ---------------------------------------------------------------------------
# Market Profile (Technical)
#   Intraday, session-based: POC / Value Area / Initial Balance / volume-at-price /
#   TPO. Needs intraday bars from yfinance; when they are unavailable the result
#   carries dataAvailability.status == "unavailable" and no levels.
# ---------------------------------------------------------------------------

MARKET_PROFILE_ID = "market_profile"


class MarketProfileParams(CamelModel):
    """Validated parameters (built from ``mp_*`` query params by the router)."""

    interval: Literal["1m", "5m", "15m", "30m"] = "5m"
    # Session (trading day) to profile; default = latest session in the data.
    session_date: datetime.date | None = None
    # Price bucket size; default = automatic (about 60 buckets across the session range).
    tick_size: float | None = Field(None, gt=0, le=1000)
    value_area_pct: float = Field(70.0, ge=50.0, le=95.0)
    # Compact POC/VAH/VAL/IB summaries of the other recent sessions.
    recent_sessions: int = Field(3, ge=0, le=10)


class MarketProfileParameters(CamelModel):
    interval: str
    session_date: str | None = None
    tick_size: float | None = None
    tick_size_mode: str
    value_area_pct: float
    recent_sessions: int
    tpo_period_minutes: int
    initial_balance_minutes: int
    volume_distribution: str


class MarketProfileAvailability(CamelModel):
    # available = volume and TPO profile; partial = TPO only (no volume reported) or
    # an incomplete / thin session; unavailable = nothing could be computed.
    status: Literal["available", "partial", "unavailable"]
    reason: str | None = None
    source: str
    interval: str
    timezone: str | None = None
    bars_used: int = 0
    expected_bars: int | None = None
    session_date: str | None = None
    session_start: str | None = None
    session_end: str | None = None
    session_complete: bool | None = None
    sessions_available: list[str] = []


class MarketProfileInitialBalance(CamelModel):
    start: str
    end: str
    high: float
    low: float
    range: float
    complete: bool
    # session extension beyond the IB (>= 0), and where the last close sits.
    extension_above: float
    extension_below: float
    last_close_vs_ib: Literal["above", "inside", "below"]


class MarketProfileLevels(CamelModel):
    poc: float
    vah: float
    val: float
    poc_basis: Literal["volume", "tpo"]
    value_area_target_pct: float
    value_area_actual_pct: float
    session_open: float
    session_high: float
    session_low: float
    session_close: float
    total_volume: float
    tick_size: float
    price_bins: int
    initial_balance: MarketProfileInitialBalance | None = None


class MarketProfileVolumeLevel(CamelModel):
    price: float
    volume: float
    volume_pct: float
    in_value_area: bool
    is_poc: bool


class MarketProfileTpoLevel(CamelModel):
    price: float
    tpo_count: int
    letters: str
    in_value_area: bool
    is_poc: bool
    in_initial_balance: bool


class MarketProfileSessionSummary(CamelModel):
    session_date: str
    poc: float | None = None
    vah: float | None = None
    val: float | None = None
    session_high: float | None = None
    session_low: float | None = None
    ib_high: float | None = None
    ib_low: float | None = None
    total_volume: float | None = None
    complete: bool | None = None


class MarketProfileResult(Set3AnalysisBase):
    category: Literal["technical"] = "technical"
    calculation_status: Literal["ok", "partial", "unavailable"] = "ok"
    parameters: MarketProfileParameters
    data_availability: MarketProfileAvailability
    levels: MarketProfileLevels | None = None
    volume_profile: list[MarketProfileVolumeLevel] = []
    tpo_profile: list[MarketProfileTpoLevel] = []
    recent_sessions: list[MarketProfileSessionSummary] = []


# ---------------------------------------------------------------------------
# Bayesian Return & Risk Model (Quantitative)
# ---------------------------------------------------------------------------


class BayesianParams(CamelModel):
    """Validated parameters (built from query params by the router)."""

    # --- setup definition (daily bars) ---
    horizon_days: int = Field(1, ge=1, le=20)
    setup_direction: Literal["up", "down", "any"] = "up"
    gap_min_pct: float = Field(0.5, ge=0, le=20)
    min_relative_volume: float = Field(1.5, ge=0, le=20)
    volume_lookback: int = Field(20, ge=5, le=250)
    min_setup_observations: int = Field(20, ge=5, le=1000)
    # Calendar-day window ending at the newest price; None = all stored history.
    lookback_days: int | None = Field(None, ge=90, le=36_500)
    # --- prior (Normal-Inverse-Gamma), in percent units ---
    prior_mean_pct: float = Field(0.0, ge=-5, le=5)
    prior_strength: float = Field(1.0, gt=0, le=100)  # kappa0 (pseudo-observations)
    prior_dof: float = Field(4.0, ge=3, le=100)  # nu0
    # --- risk / sizing metrics ---
    loss_threshold_pct: float = Field(1.0, gt=0, le=50)
    kelly_fraction_multiplier: float = Field(0.5, gt=0, le=1)
    kelly_cap: float = Field(1.0, gt=0, le=1)
    # --- reproducibility of the (only) Monte-Carlo step ---
    seed: int = Field(42, ge=0, le=2**31 - 1)
    n_draws: int = Field(20_000, ge=1_000, le=200_000)
    max_events: int = Field(50, ge=0, le=500)


class BayesianSetupDefinition(CamelModel):
    direction: str
    gap_min_pct: float
    min_relative_volume: float
    volume_lookback: int
    horizon_days: int
    condition: str
    entry_timing: str
    outcome_definition: str
    sampling: str


class BayesianSample(CamelModel):
    """Empirical (data-derived) statistics of the outcome sample, in %."""

    observations: int
    mean_pct: float | None = None
    std_pct: float | None = None
    median_pct: float | None = None
    min_pct: float | None = None
    max_pct: float | None = None
    skewness: float | None = None
    excess_kurtosis: float | None = None
    positive_share_pct: float | None = None
    empirical_var95_pct: float | None = None
    empirical_es95_pct: float | None = None


class BayesianPrior(CamelModel):
    """ASSUMPTION block - these are inputs, not results."""

    mean_pct: float
    strength_kappa0: float
    dof_nu0: float
    scale_sigma0_pct: float
    scale_source: str


class BayesianPosterior(CamelModel):
    """Posterior of the mean outcome mu (Student-t) and of sigma."""

    mean_pct: float
    mean_lower90_pct: float
    mean_upper90_pct: float
    prob_mean_positive: float
    sigma_pct: float
    kappa_n: float
    dof_nu_n: float


class BayesianPredictive(CamelModel):
    """Posterior predictive distribution of ONE new outcome (Student-t), in %."""

    location_pct: float
    scale_pct: float
    dof: float
    mean_pct: float
    std_pct: float
    p05_pct: float
    p25_pct: float
    p50_pct: float
    p75_pct: float
    p95_pct: float
    prob_gain: float
    prob_loss: float
    loss_threshold_pct: float
    prob_loss_beyond_threshold: float
    var95_pct: float
    es95_pct: float


class BayesianDistribution(CamelModel):
    label: str
    sample: BayesianSample
    prior: BayesianPrior
    posterior: BayesianPosterior | None = None
    predictive: BayesianPredictive | None = None
    sample_adequate: bool
    note: str | None = None


class BayesianComparison(CamelModel):
    prob_setup_mean_exceeds_baseline: float
    mean_difference_median_pct: float
    mean_difference_lower90_pct: float
    mean_difference_upper90_pct: float
    method: str


class BayesianKelly(CamelModel):
    """Analytical position-sizing METRIC - not an order / execution instruction."""

    applicable: bool
    reason: str | None = None
    formula: str
    full_kelly_fraction: float | None = None
    posterior_p05: float | None = None
    posterior_p50: float | None = None
    posterior_p95: float | None = None
    prob_positive_edge: float | None = None
    fraction_multiplier: float
    cap: float
    uncertainty_adjusted_fraction: float | None = None
    safeguards: list[str]


class BayesianPdfPoint(CamelModel):
    x: float
    setup: float | None = None
    baseline: float


class BayesianHistogramBin(CamelModel):
    x_start: float
    x_end: float
    setup_density: float | None = None
    baseline_density: float


class BayesianSetupEvent(CamelModel):
    date: str
    gap_pct: float
    relative_volume: float
    forward_return_pct: float | None = None


class BayesianCurrent(CamelModel):
    date: str
    gap_pct: float | None = None
    relative_volume: float | None = None
    setup_active: bool | None = None
    note: str | None = None


class BayesianParameters(CamelModel):
    horizon_days: int
    setup_direction: str
    gap_min_pct: float
    min_relative_volume: float
    volume_lookback: int
    min_setup_observations: int
    lookback_days: int | None = None
    prior_mean_pct: float
    prior_strength: float
    prior_dof: float
    loss_threshold_pct: float
    kelly_fraction_multiplier: float
    kelly_cap: float
    seed: int
    n_draws: int
    reproducible: bool
    price_basis: str
    monte_carlo_used_for: list[str]


class BayesianPeriod(CamelModel):
    start_date: str
    end_date: str
    bars: int


class BayesianReturnRiskResult(Set3AnalysisBase):
    category: Literal["quantitative"] = "quantitative"
    parameters: BayesianParameters
    setup: BayesianSetupDefinition
    period: BayesianPeriod
    current: BayesianCurrent
    baseline: BayesianDistribution
    conditional: BayesianDistribution | None = None
    comparison: BayesianComparison | None = None
    kelly: BayesianKelly | None = None
    # x in % return; densities are per 1 % (comparable between series)
    predictive_pdf_chart: list[BayesianPdfPoint] = []
    mean_posterior_pdf_chart: list[BayesianPdfPoint] = []
    empirical_histogram: list[BayesianHistogramBin] = []
    recent_events: list[BayesianSetupEvent] = []


# ---------------------------------------------------------------------------
# Statistical Control Chart Strategy (Quantitative)
# ---------------------------------------------------------------------------


class ControlChartParams(CamelModel):
    """Validated parameters (built from query params by the router)."""

    series: Literal["returns", "price"] = "returns"
    return_type: Literal["log", "simple"] = "log"
    window: int = Field(60, ge=20, le=500)
    sigma_method: Literal["std", "moving_range"] = "std"
    rules: str = "1,2,3,4,5,6,7"  # comma-separated subset of 1..7
    recent_bars: int = Field(10, ge=1, le=120)
    series_points: int = Field(250, ge=10, le=5000)
    max_events: int = Field(50, ge=0, le=500)

    @model_validator(mode="after")
    def _validate(self) -> "ControlChartParams":
        try:
            ids = sorted({int(p) for p in self.rules.split(",") if p.strip()})
        except ValueError as exc:
            raise ValueError("rules must be a comma-separated list of integers 1-7") from exc
        if not ids or any(i < 1 or i > 7 for i in ids):
            raise ValueError("rules must be a non-empty subset of 1,2,3,4,5,6,7")
        self.rules = ",".join(str(i) for i in ids)
        return self


class ControlChartParameters(CamelModel):
    series: str
    return_type: str | None = None
    window: int
    sigma_method: str
    rules_enabled: list[int]
    recent_bars: int
    series_points: int
    baseline: str
    value_unit: str


class ControlChartRule(CamelModel):
    id: int
    name: str
    definition: str
    direction_meaning: str
    enabled: bool
    trigger_bars: int
    episodes: int
    trigger_rate_pct: float | None = None
    # Share of bars flagged when the series is iid N(0,1) with KNOWN centre
    # and sigma (seeded simulation) - the benchmark for "unusual".
    nominal_rate_pct: float | None = None
    last_triggered_date: str | None = None
    active_now: bool
    active_recent: bool


class ControlChartEvent(CamelModel):
    """First bar of a rule episode."""

    date: str
    rule: int
    rule_name: str
    direction: Literal["above", "below", "up", "down", "none"]
    value: float
    z_score: float | None = None


class ControlChartCurrent(CamelModel):
    date: str
    value: float
    center: float | None = None
    sigma: float | None = None
    upper_control_limit: float | None = None
    lower_control_limit: float | None = None
    z_score: float | None = None
    zone: str | None = None
    state: Literal[
        "in_control", "out_of_control_above", "out_of_control_below", "out_of_control_other"
    ]
    active_rules: list[int]
    recent_rules: list[int]


class ControlChartAssumptionChecks(CamelModel):
    observations: int
    lag1_autocorrelation: float | None = None
    autocorrelation_significant: bool | None = None
    skewness: float | None = None
    excess_kurtosis: float | None = None
    beyond_3sigma_rate_pct: float | None = None
    nominal_beyond_3sigma_rate_pct: float | None = None
    stationarity_note: str


class ControlChartPoint(CamelModel):
    date: str
    value: float
    center: float | None = None
    upper_control_limit: float | None = None
    lower_control_limit: float | None = None
    upper_2sigma: float | None = None
    lower_2sigma: float | None = None
    upper_1sigma: float | None = None
    lower_1sigma: float | None = None
    z_score: float | None = None
    rules: list[int] = []


class ControlChartResult(Set3AnalysisBase):
    category: Literal["quantitative"] = "quantitative"
    parameters: ControlChartParameters
    rules: list[ControlChartRule]
    current: ControlChartCurrent
    assumption_checks: ControlChartAssumptionChecks
    events: list[ControlChartEvent]
    chart_data: list[ControlChartPoint]


# ---------------------------------------------------------------------------
# Per-category ``strategies`` containers
#   one optional field per registered strategy; field name == registry key
# ---------------------------------------------------------------------------


class TechnicalSet3Strategies(CamelModel):
    rsi_macd_strategy: RsiMacdResult | None = None
    moving_average_cross: MaCrossResult | None = None
    market_profile: MarketProfileResult | None = None


class QuantitativeSet3Strategies(CamelModel):
    randomized_investment_simulation: RandomizedInvestmentSimulation | None = None
    bayesian_return_risk_model: BayesianReturnRiskResult | None = None
    statistical_control_chart_strategy: ControlChartResult | None = None


class RegimeSet3Strategies(CamelModel):
    pass


class CalendarSet3Strategies(CamelModel):
    pass


class PortfolioSet3Strategies(CamelModel):
    pass


# ---------------------------------------------------------------------------
# Per-category response bodies (wrapped in ApiResponse[...] by the router)
# ---------------------------------------------------------------------------


class Set3StrategyInfo(CamelModel):
    key: str
    title: str


class Set3CategoryBase(CamelModel):
    symbol: str
    set_name: str = "set3"
    category: str
    registered_strategies: list[Set3StrategyInfo] = []
    # strategy key -> why it is null (insufficient data, failure, ...)
    unavailable: dict[str, str] = {}


class TechnicalSet3Response(Set3CategoryBase):
    category: str = "technical"
    strategies: TechnicalSet3Strategies = TechnicalSet3Strategies()


class QuantitativeSet3Response(Set3CategoryBase):
    category: str = "quantitative"
    strategies: QuantitativeSet3Strategies = QuantitativeSet3Strategies()


class RegimeSet3Response(Set3CategoryBase):
    category: str = "regime"
    strategies: RegimeSet3Strategies = RegimeSet3Strategies()


class CalendarSet3Response(Set3CategoryBase):
    category: str = "calendar"
    strategies: CalendarSet3Strategies = CalendarSet3Strategies()


class PortfolioSet3Response(Set3CategoryBase):
    category: str = "portfolio"
    strategies: PortfolioSet3Strategies = PortfolioSet3Strategies()
