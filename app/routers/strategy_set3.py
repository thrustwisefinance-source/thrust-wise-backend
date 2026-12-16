"""
Set 3 strategy endpoints (independent of routers/strategy.py).

    GET /api/etfs/{symbol}/strategies/technical_set3   (rsi_macd_strategy, moving_average_cross, market_profile)
    GET /api/etfs/{symbol}/strategies/quantitative_set3
    GET /api/etfs/{symbol}/strategies/regime_set3
    GET /api/etfs/{symbol}/strategies/calendar_set3
    GET /api/etfs/{symbol}/strategies/portfolio_set3

Each endpoint returns ONLY the strategies registered for its category (see
app/strategies/set_3_strategies/<category>.py). Adding a strategy never needs
a new endpoint or a change in this file's generic flow: register it in its
category module, add its schema field, and - only if it takes query
parameters - declare those parameters on the endpoint below.

Cache: ``tw:set3:{category}:{symbol}:{newest_price_date}:{fingerprint}`` -
a separate namespace per category; existing ``tw:v*`` keys are never read,
written or purged. Requests that are not deterministic (e.g. the random
simulation without a ``seed``) bypass the cache.

Existing infrastructure is reused through imports only: resolve_meta /
load_prices (routers.deps), the Redis cache (services.cache), ApiResponse,
and the global exception handlers (error envelope).
"""

from __future__ import annotations

import asyncio
import datetime
import logging
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import DailyPrice
from app.routers.deps import load_prices, resolve_meta
from app.schemas.common import ApiResponse
from app.schemas.strategy_set3 import (
    MA_CROSS_ID,
    MARKET_PROFILE_ID,
    BayesianParams,
    CalendarSet3Response,
    ControlChartParams,
    MaCrossParams,
    MarketProfileParams,
    PortfolioSet3Response,
    QuantitativeSet3Response,
    RandomizedSimulationParams,
    RegimeSet3Response,
    RsiMacdParams,
    Set3StrategyInfo,
    TechnicalSet3Response,
)
from app.services import cache
from app.strategies.set_3_strategies import CATEGORY_REGISTRIES
from app.strategies.set_3_strategies.common import (
    Set3Context,
    Set3Strategy,
    Set3StrategyUnavailable,
    build_cache_key,
    params_fingerprint,
    prices_to_frame,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/etfs", tags=["strategy-set3"])

StrategiesQuery = Annotated[
    str | None,
    Query(
        description=(
            "Comma-separated strategy keys to run (default: every strategy "
            "registered for this category)."
        ),
    ),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _select_strategies(category: str, csv: str | None) -> list[Set3Strategy]:
    registry = CATEGORY_REGISTRIES[category]
    if not csv:
        return list(registry.values())
    keys = [k.strip() for k in csv.split(",") if k.strip()]
    unknown = [k for k in keys if k not in registry]
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unknown {category}_set3 strategies: {', '.join(unknown)}. "
                f"Available: {', '.join(registry) or '(none registered yet)'}"
            ),
        )
    return [registry[k] for k in dict.fromkeys(keys)]


async def _latest_price_date(db: AsyncSession, symbol: str) -> datetime.date | None:
    return await db.scalar(
        select(func.max(DailyPrice.date)).where(DailyPrice.symbol == symbol)
    )


async def _load_frame(db: AsyncSession, symbol: str):
    return prices_to_frame(await load_prices(db, symbol))


def _dump(params: Any) -> Any:
    return params.model_dump(mode="json") if hasattr(params, "model_dump") else params


def _params_dict(params_by_key: dict[str, Any], key: str) -> Any:
    return params_by_key.get(key)


async def _run_category(
    category: str,
    symbol: str,
    db: AsyncSession,
    strategies_csv: str | None,
    params_by_key: dict[str, Any] | None = None,
) -> ApiResponse:
    params_by_key = params_by_key or {}
    meta = resolve_meta(symbol)  # 404 for unknown symbols (same as existing API)
    specs = _select_strategies(category, strategies_csv)
    base = {
        "symbol": meta.symbol,
        "category": category,
        "registered_strategies": [
            Set3StrategyInfo(key=s.key, title=s.title)
            for s in CATEGORY_REGISTRIES[category].values()
        ],
    }
    response_cls = _RESPONSE_MODELS[category]

    if not specs:
        return ApiResponse(
            data=response_cls(**base),
            message=f"No Set 3 {category} strategies are registered yet.",
        )

    # ---- cache lookup (symbol + extra symbols' newest dates are part of the key)
    last_date = await _latest_price_date(db, meta.symbol)
    if last_date is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Price data for {meta.symbol} has not been ingested yet. "
                "Try again shortly."
            ),
        )
    extra_symbols = sorted(
        {s for spec in specs for s in spec.required_symbols(_params_dict(params_by_key, spec.key))}
        - {meta.symbol}
    )
    extra_dates = {s: await _latest_price_date(db, s) for s in extra_symbols}
    cacheable = all(spec.cacheable(_params_dict(params_by_key, spec.key)) for spec in specs)
    cache_key = build_cache_key(
        category,
        meta.symbol,
        data_version=last_date.isoformat(),
        fingerprint=params_fingerprint(
            {
                "strategies": [s.key for s in specs],
                "params": {
                    s.key: _dump(_params_dict(params_by_key, s.key))
                    for s in specs
                    if _params_dict(params_by_key, s.key) is not None
                },
                "extra_dates": {k: str(v) for k, v in extra_dates.items()},
            }
        ),
    )

    payload = await cache.get_json(cache_key) if cacheable else None
    if payload is None:
        payload, cache_ok = await _compute_payload(
            db, meta.symbol, specs, params_by_key, extra_symbols
        )
        if cacheable and cache_ok:
            await cache.set_json(cache_key, payload)

    unavailable: dict[str, str] = payload["unavailable"]
    data = response_cls(**base, strategies=payload["strategies"], unavailable=unavailable)
    message = (
        "; ".join(f"{k}: {v}" for k, v in unavailable.items()) if unavailable else None
    )
    return ApiResponse(data=data, message=message)


async def _compute_payload(
    db: AsyncSession,
    symbol: str,
    specs: list[Set3Strategy],
    params_by_key: dict[str, Any],
    extra_symbols: list[str],
) -> tuple[dict, bool]:
    """Compute every selected strategy. One failing strategy never breaks the
    others. Returns (payload, cacheable) - transient failures are not cached."""
    frame = await _load_frame(db, symbol)
    extra = {s: await _load_frame(db, s) for s in extra_symbols}
    strategies_out: dict[str, Any] = {}
    unavailable: dict[str, str] = {}
    cache_ok = True
    for spec in specs:
        ctx = Set3Context(
            symbol=symbol,
            prices=frame,
            extra_prices=extra,
            params=_params_dict(params_by_key, spec.key),
        )
        try:
            # CPU-bound numpy work: keep it off the event loop
            strategies_out[spec.key] = await asyncio.to_thread(spec.compute, ctx)
        except Set3StrategyUnavailable as exc:
            strategies_out[spec.key] = None
            unavailable[spec.key] = str(exc)
        except Exception:  # noqa: BLE001 - never break the other strategies
            logger.exception("Set 3 strategy %s failed for %s", spec.key, symbol)
            strategies_out[spec.key] = None
            unavailable[spec.key] = "Computation failed; please try again later."
            cache_ok = False
    return {"strategies": strategies_out, "unavailable": unavailable}, cache_ok


_RESPONSE_MODELS = {
    "technical": TechnicalSet3Response,
    "quantitative": QuantitativeSet3Response,
    "regime": RegimeSet3Response,
    "calendar": CalendarSet3Response,
    "portfolio": PortfolioSet3Response,
}


# ---------------------------------------------------------------------------
# Query-parameter dependency: Randomized Investment Simulation
# (pydantic models as Query params need FastAPI >= 0.115; the repo pins 0.111,
#  so parameters are declared explicitly and validated by the model.)
# ---------------------------------------------------------------------------


def randomized_simulation_params(
    initial_capital: float = Query(10_000.0, gt=0, le=1e12, description="Starting cash per simulation"),
    start_date: datetime.date | None = Query(None, description="Historical window start (YYYY-MM-DD); default: first stored price"),
    end_date: datetime.date | None = Query(None, description="Historical window end (YYYY-MM-DD); default: last stored price"),
    buy_probability: float = Query(0.5, ge=0, le=1, description="P(buy) each day"),
    sell_probability: float = Query(0.5, ge=0, le=1, description="P(sell) each day; buy+sell must be <= 1, remainder = hold"),
    max_purchase_allocation_percent: float = Query(50.0, gt=0, le=100, description="Max % of cash spent on one buy"),
    max_sell_percent: float = Query(50.0, gt=0, le=100, description="Max % of held shares sold in one sell"),
    iterations: int = Query(100, ge=1, le=1000, description="Number of independent simulations"),
    seed: int | None = Query(None, ge=0, le=2**31 - 1, description="Random seed; supply it for reproducible (and cacheable) runs"),
    benchmark_symbol: str = Query("SPY", min_length=1, max_length=10, description="Benchmark Buy & Hold symbol (S&P 500 proxy)"),
    commission_percent: float = Query(0.05, ge=0, le=5, description="Commission as % of trade value"),
    commission_per_trade: float = Query(0.0, ge=0, le=1000, description="Flat commission per trade"),
    chart_max_points: int = Query(400, ge=10, le=2000, description="Max points in chartData"),
) -> RandomizedSimulationParams:
    try:
        return RandomizedSimulationParams(
            initial_capital=initial_capital,
            start_date=start_date,
            end_date=end_date,
            buy_probability=buy_probability,
            sell_probability=sell_probability,
            max_purchase_allocation_percent=max_purchase_allocation_percent,
            max_sell_percent=max_sell_percent,
            iterations=iterations,
            seed=seed,
            benchmark_symbol=benchmark_symbol,
            commission_percent=commission_percent,
            commission_per_trade=commission_per_trade,
            chart_max_points=chart_max_points,
        )
    except ValidationError as exc:
        msg = "; ".join(e["msg"].removeprefix("Value error, ") for e in exc.errors())
        raise HTTPException(status_code=422, detail=msg) from exc


def _params_error(exc: ValidationError) -> HTTPException:
    msg = "; ".join(e["msg"].removeprefix("Value error, ") for e in exc.errors())
    return HTTPException(status_code=422, detail=msg)


def rsi_macd_params(
    rsi_period: int = Query(14, ge=2, le=100, description="RSI look-back (bars)"),
    rsi_oversold: float = Query(30.0, gt=0, lt=50, description="RSI level below which a BUY state needs MACD above its signal line"),
    rsi_overbought: float = Query(70.0, gt=50, lt=100, description="RSI level above which a SELL state needs MACD below its signal line"),
    macd_fast: int = Query(12, ge=2, le=100, description="MACD fast EMA span"),
    macd_slow: int = Query(26, ge=3, le=250, description="MACD slow EMA span (must exceed macd_fast)"),
    macd_signal: int = Query(9, ge=2, le=100, description="MACD signal-line EMA span"),
    series_points: int = Query(250, ge=10, le=5000, description="Most recent bars returned in chartData"),
) -> RsiMacdParams:
    try:
        return RsiMacdParams(
            rsi_period=rsi_period,
            rsi_oversold=rsi_oversold,
            rsi_overbought=rsi_overbought,
            macd_fast=macd_fast,
            macd_slow=macd_slow,
            macd_signal=macd_signal,
            series_points=series_points,
        )
    except ValidationError as exc:
        raise _params_error(exc) from exc


def ma_cross_params(
    short_period: int = Query(60, ge=2, le=400, description="Moving Average Cross: short moving-average period (days)"),
    long_period: int = Query(200, ge=3, le=1000, description="Moving Average Cross: long moving-average period (days); must exceed short_period"),
    ma_type: Literal["sma", "ema"] = Query("sma", description="Moving Average Cross: simple or exponential averages"),
    ma_max_signals: int = Query(50, ge=0, le=500, description="Moving Average Cross: most recent crossovers returned"),
    ma_series_points: int = Query(250, ge=10, le=5000, description="Moving Average Cross: most recent bars returned in chartData"),
) -> MaCrossParams:
    try:
        return MaCrossParams(
            short_period=short_period,
            long_period=long_period,
            ma_type=ma_type,
            max_signals=ma_max_signals,
            series_points=ma_series_points,
        )
    except ValidationError as exc:
        raise _params_error(exc) from exc


def market_profile_params(
    mp_interval: Literal["1m", "5m", "15m", "30m"] = Query("5m", description="Market Profile: intraday bar size (1m ~7 days of history, others ~60 days)"),
    mp_session_date: datetime.date | None = Query(None, description="Market Profile: session (trading day) to profile; default latest available"),
    mp_tick_size: float | None = Query(None, gt=0, le=1000, description="Market Profile: price bucket size; default automatic (~60 buckets)"),
    mp_value_area_pct: float = Query(70.0, ge=50, le=95, description="Market Profile: share of volume inside the Value Area (%)"),
    mp_recent_sessions: int = Query(3, ge=0, le=10, description="Market Profile: other recent sessions summarised (POC/VAH/VAL/IB)"),
) -> MarketProfileParams:
    try:
        return MarketProfileParams(
            interval=mp_interval,
            session_date=mp_session_date,
            tick_size=mp_tick_size,
            value_area_pct=mp_value_area_pct,
            recent_sessions=mp_recent_sessions,
        )
    except ValidationError as exc:
        raise _params_error(exc) from exc


def bayesian_params(
    bayes_horizon_days: int = Query(1, ge=1, le=20, description="Outcome horizon: return from the setup day's close to the close N trading days later"),
    bayes_setup_direction: Literal["up", "down", "any"] = Query("up", description="Opening-gap direction that defines the setup"),
    bayes_gap_min_pct: float = Query(0.5, ge=0, le=20, description="Minimum opening gap vs previous close (%)"),
    bayes_min_relative_volume: float = Query(1.5, ge=0, le=20, description="Minimum volume / average volume of the previous look-back days"),
    bayes_volume_lookback: int = Query(20, ge=5, le=250, description="Days used for the average-volume baseline"),
    bayes_min_setup_observations: int = Query(20, ge=5, le=1000, description="Independent setup outcomes required before the sample is called adequate (and Kelly is shown)"),
    bayes_lookback_days: int | None = Query(None, ge=90, le=36500, description="Calendar-day window ending at the newest price; default all stored history"),
    bayes_prior_mean_pct: float = Query(0.0, ge=-5, le=5, description="Prior mean return (%); 0 = no edge a priori"),
    bayes_prior_strength: float = Query(1.0, gt=0, le=100, description="Prior strength kappa0 in pseudo-observations"),
    bayes_prior_dof: float = Query(4.0, ge=3, le=100, description="Prior degrees of freedom nu0 (variance prior)"),
    bayes_loss_threshold_pct: float = Query(1.0, gt=0, le=50, description="Loss size (%) for P(loss beyond threshold)"),
    bayes_kelly_fraction_multiplier: float = Query(0.5, gt=0, le=1, description="Fractional-Kelly multiplier applied to the uncertainty-adjusted fraction"),
    bayes_kelly_cap: float = Query(1.0, gt=0, le=1, description="Upper cap of the Kelly metric (1 = no leverage)"),
    bayes_seed: int = Query(42, ge=0, le=2**31 - 1, description="Seed of the Monte-Carlo step (comparison + Kelly uncertainty)"),
    bayes_n_draws: int = Query(20000, ge=1000, le=200000, description="Monte-Carlo draws"),
    bayes_max_events: int = Query(50, ge=0, le=500, description="Most recent setup events returned"),
) -> BayesianParams:
    try:
        return BayesianParams(
            horizon_days=bayes_horizon_days,
            setup_direction=bayes_setup_direction,
            gap_min_pct=bayes_gap_min_pct,
            min_relative_volume=bayes_min_relative_volume,
            volume_lookback=bayes_volume_lookback,
            min_setup_observations=bayes_min_setup_observations,
            lookback_days=bayes_lookback_days,
            prior_mean_pct=bayes_prior_mean_pct,
            prior_strength=bayes_prior_strength,
            prior_dof=bayes_prior_dof,
            loss_threshold_pct=bayes_loss_threshold_pct,
            kelly_fraction_multiplier=bayes_kelly_fraction_multiplier,
            kelly_cap=bayes_kelly_cap,
            seed=bayes_seed,
            n_draws=bayes_n_draws,
            max_events=bayes_max_events,
        )
    except ValidationError as exc:
        raise _params_error(exc) from exc


def control_chart_params(
    spc_series: Literal["returns", "price"] = Query("returns", description="Charted variable; 'price' is non-stationary (see limitations)"),
    spc_return_type: Literal["log", "simple"] = Query("log", description="Return definition when spc_series=returns"),
    spc_window: int = Query(60, ge=20, le=500, description="Trailing baseline window (bars) for centre line and sigma"),
    spc_sigma_method: Literal["std", "moving_range"] = Query("std", description="Sigma estimate: sample standard deviation or mean moving range / 1.128"),
    spc_rules: str = Query("1,2,3,4,5,6,7", description="Comma-separated Nelson rules to evaluate (subset of 1-7)"),
    spc_recent_bars: int = Query(10, ge=1, le=120, description="Bars considered 'recent' for activeRecent flags"),
    spc_series_points: int = Query(250, ge=10, le=5000, description="Most recent bars returned in chartData"),
    spc_max_events: int = Query(50, ge=0, le=500, description="Most recent rule episodes returned"),
) -> ControlChartParams:
    try:
        return ControlChartParams(
            series=spc_series,
            return_type=spc_return_type,
            window=spc_window,
            sigma_method=spc_sigma_method,
            rules=spc_rules,
            recent_bars=spc_recent_bars,
            series_points=spc_series_points,
            max_events=spc_max_events,
        )
    except ValidationError as exc:
        raise _params_error(exc) from exc


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get(
    "/{symbol}/strategies/technical_set3",
    response_model=ApiResponse[TechnicalSet3Response],
)
async def get_technical_set3(
    symbol: str,
    strategies: StrategiesQuery = None,
    rsi_macd: RsiMacdParams = Depends(rsi_macd_params),
    ma_cross: MaCrossParams = Depends(ma_cross_params),
    market_profile: MarketProfileParams = Depends(market_profile_params),
    db: AsyncSession = Depends(get_db),
):
    """Set 3 technical strategies (indicators, price action, trend). The RSI / MACD
    parameters apply to ``rsi_macd_strategy``; ``short_period`` / ``long_period`` / ``ma_*``
    apply to ``moving_average_cross`` (select it with ``?strategies=moving_average_cross``);
    ``mp_*`` apply to ``market_profile`` (intraday, ``?strategies=market_profile``)."""
    return await _run_category(
        "technical",
        symbol,
        db,
        strategies,
        {"rsi_macd_strategy": rsi_macd, MA_CROSS_ID: ma_cross, MARKET_PROFILE_ID: market_profile},
    )


@router.get(
    "/{symbol}/strategies/quantitative_set3",
    response_model=ApiResponse[QuantitativeSet3Response],
    # Shadowed at runtime by the superset route in routers/strategies_set3.py (registered first).
    # Hidden from the schema so Swagger documents the route that actually answers requests.
    include_in_schema=False,
)
async def get_quantitative_set3(
    symbol: str,
    strategies: StrategiesQuery = None,
    sim: RandomizedSimulationParams = Depends(randomized_simulation_params),
    bayes: BayesianParams = Depends(bayesian_params),
    spc: ControlChartParams = Depends(control_chart_params),
    db: AsyncSession = Depends(get_db),
):
    """Set 3 quantitative strategies, incl. the Randomized Investment Simulation
    (unprefixed parameters), the Bayesian Return and Risk Model (``bayes_*``) and the
    Statistical Control Chart Strategy (``spc_*``)."""
    return await _run_category(
        "quantitative",
        symbol,
        db,
        strategies,
        {
            "randomized_investment_simulation": sim,
            "bayesian_return_risk_model": bayes,
            "statistical_control_chart_strategy": spc,
        },
    )


@router.get(
    "/{symbol}/strategies/regime_set3",
    response_model=ApiResponse[RegimeSet3Response],
)
async def get_regime_set3(
    symbol: str, strategies: StrategiesQuery = None, db: AsyncSession = Depends(get_db)
):
    """Set 3 market-regime strategies."""
    return await _run_category("regime", symbol, db, strategies)


@router.get(
    "/{symbol}/strategies/calendar_set3",
    response_model=ApiResponse[CalendarSet3Response],
)
async def get_calendar_set3(
    symbol: str, strategies: StrategiesQuery = None, db: AsyncSession = Depends(get_db)
):
    """Set 3 calendar / seasonality strategies."""
    return await _run_category("calendar", symbol, db, strategies)


@router.get(
    "/{symbol}/strategies/portfolio_set3",
    response_model=ApiResponse[PortfolioSet3Response],
)
async def get_portfolio_set3(
    symbol: str, strategies: StrategiesQuery = None, db: AsyncSession = Depends(get_db)
):
    """Set 3 portfolio / allocation strategies."""
    return await _run_category("portfolio", symbol, db, strategies)
