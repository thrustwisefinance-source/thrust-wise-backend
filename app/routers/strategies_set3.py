"""
Additive Set 3 quantitative ETF strategies.

    GET /api/etfs/{symbol}/strategies/quantitative_set3

Adds strategies next to the existing ``randomized_investment_simulation``:

    asymmetric_volatility_persistence   (Quantitative -> Risk Management)
    fed_model_relative_valuation        (Quantitative -> Asset Allocation /
                                         Relative Valuation)
    bayesian_return_risk_model          (Quantitative -> Bayesian Return & Risk;
                                         registry strategy, ``bayes_*`` params)
    statistical_control_chart_strategy  (Quantitative -> Statistical Process
                                         Control; registry strategy, ``spc_*`` params)

plus two opt-in strategies selected explicitly with ``?strategies=...``:

    short_iron_condor (option payoff, internal subtype "options_based")  -> ``ic_*`` params
    compound_growth_calculator (a financial projection: uses no ETF data, no price
        history and no database; the symbol in the URL is only the route key)  -> ``cg_*`` params

HOW THIS COEXISTS WITH app/routers/strategy_set3.py
The repository's registry-based Set 3 router already serves this exact path
(and the other four ``*_set3`` category paths, which stay untouched and keep
answering). A fixed-field response model there cannot carry new strategies
without editing existing files, which this delivery must not do. So this router
is included BEFORE the registry router in app/main.py and answers the
quantitative path with a strict superset: the same envelope, the unchanged
``randomizedInvestmentSimulation`` entry (computed by the existing code, same
parameters, same cache) plus the new strategies. The Bayesian and control-chart
strategies are registered in set_3_strategies/quantitative.py and are executed
through the registry router's own ``_run_category`` (same loading, caching and
error handling as the randomized simulation).

Every strategy is computed independently and error-isolated: one failing never
removes another's result. Cache keys are
``tw:set3:quantitative:{SYMBOL}:{newest_price_date}:{fingerprint}``.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import DailyPrice
from app.routers import strategy_set3 as registry_router
from app.routers.deps import resolve_meta
from app.routers.strategy_set3 import (
    bayesian_params,
    control_chart_params,
    randomized_simulation_params,
)
from app.schemas.common import ApiResponse
from app.schemas.strategies_set3 import (
    BAYESIAN_STRATEGY_ID,
    CONTROL_CHART_STRATEGY_ID,
    QUANTITATIVE_SET3_STRATEGY_KEYS,
    RANDOMIZED_STRATEGY_ID,
    AsymmetricVolatilityParams,
    COMPOUND_GROWTH_ID,
    CompoundGrowthParams,
    CompoundGrowthResult,
    FedModelParams,
    OPT_IN_STRATEGY_KEYS,
    QuantitativeSet3ExtendedResponse,
    QuantitativeSet3ExtendedStrategies,
)
from app.schemas.strategy_set3 import (
    BayesianParams,
    ControlChartParams,
    RandomizedSimulationParams,
    Set3StrategyInfo,
)
from app.strategies.set_3_strategies.base import run_isolated
from app.strategies.set_3_strategies.quantitative import (
    BAYES_NAME,
    SPC_NAME,
)
from app.strategies.set_3_strategies.quantitative_models import (
    asymmetric_volatility_persistence as avp,
)
from app.strategies.set_3_strategies.quantitative_models import (
    compound_growth,
)
from app.strategies.set_3_strategies.quantitative_models import (
    fed_model_relative_valuation as fed,
)
from app.strategies.set_3_strategies.quantitative_models import (
    money_flow_divergence as mfd,
)
from app.strategies.set_3_strategies.quantitative_models import (
    short_iron_condor as ic,
)
from app.strategies.set_3_strategies.schemas.quantitative import (
    AVP_STRATEGY_ID,
    FED_STRATEGY_ID,
    MONEY_FLOW_DIVERGENCE_ID,
    SHORT_IRON_CONDOR_ID,
    AsymmetricVolatilityResult,
    ContributionFrequency,
    CompoundingFrequency,
    ContributionTiming,
    FedModelResult,
    MoneyFlowDivergenceParams,
    MoneyFlowDivergenceResult,
    ShortIronCondorParams,
    ShortIronCondorResult,
)
from app.strategies.set_3_strategies.services import cache_service, data_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/etfs", tags=["strategy-set3-quantitative"])

CATEGORY = "quantitative"
# The Fed Model uses live provider data (P/E snapshot + Treasury series), so its
# cached result expires sooner than the price-date-keyed AVP result.
FED_CACHE_TTL_SECONDS = 6 * 3600
# Option quotes are delayed snapshots that move during the day: keep them only briefly.
IC_CACHE_TTL_SECONDS = 300
# M2 is monthly and the index month-end series only changes daily: cache for 6 hours.
MFD_CACHE_TTL_SECONDS = 6 * 3600

_TITLES = {
    RANDOMIZED_STRATEGY_ID: "Randomized Investment Simulation (Antifragility Experiment)",
    AVP_STRATEGY_ID: avp.DESCRIPTOR.name,
    FED_STRATEGY_ID: fed.DESCRIPTOR.name,
    SHORT_IRON_CONDOR_ID: ic.DESCRIPTOR.name,
    MONEY_FLOW_DIVERGENCE_ID: mfd.NAME,
    COMPOUND_GROWTH_ID: "Compound Growth Calculator",
    BAYESIAN_STRATEGY_ID: BAYES_NAME,
    CONTROL_CHART_STRATEGY_ID: SPC_NAME,
}
# Strategies implemented in the registry module set_3_strategies/quantitative.py
REGISTRY_STRATEGY_IDS = (BAYESIAN_STRATEGY_ID, CONTROL_CHART_STRATEGY_ID)

StrategiesQuery = Annotated[
    str | None,
    Query(
        description=(
            "Comma-separated strategy keys to run (default: all of "
            + ", ".join(k for k in QUANTITATIVE_SET3_STRATEGY_KEYS if k not in OPT_IN_STRATEGY_KEYS)
            + "). Options-based strategies ("
            + ", ".join(OPT_IN_STRATEGY_KEYS)
            + ") run only when listed explicitly."
        )
    ),
]


# ---------------------------------------------------------------------------
# Query-parameter dependencies (validated by the pydantic parameter models)
# ---------------------------------------------------------------------------


def _validation_error(exc: ValidationError) -> HTTPException:
    msg = "; ".join(
        f"{'.'.join(str(p) for p in e['loc'])}: {e['msg'].removeprefix('Value error, ')}"
        for e in exc.errors()
    )
    return HTTPException(status_code=422, detail=msg)


def avp_params(
    avp_return_type: Literal["log", "simple"] = Query("log", description="Return definition"),
    avp_lookback_days: int | None = Query(None, ge=90, le=36500, description="Calendar-day window ending at the newest price; default all stored history"),
    avp_vol_window: int = Query(21, ge=2, le=252, description="Rolling volatility window (trading days)"),
    avp_acf_max_lag: int = Query(20, ge=1, le=100, description="Maximum lag for the squared-return autocorrelation / Ljung-Box test"),
    avp_shock_horizon: int = Query(5, ge=1, le=60, description="Days of forward realised volatility measured after each shock"),
    avp_shock_threshold_sigma: float = Query(0.0, ge=0, le=3, description="Shock size in standard deviations; 0 = any negative / positive return"),
    avp_annualization_factor: int = Query(252, ge=1, le=366, description="Trading days per year used to annualise volatility"),
    avp_garch_enabled: bool = Query(True, description="Estimate GARCH / GJR-GARCH when enough data exist"),
    avp_garch_model: Literal["garch", "gjr"] = Query("gjr", description="gjr = asymmetric GJR-GARCH(1,1); garch = symmetric GARCH(1,1)"),
    avp_garch_max_observations: int = Query(2500, ge=250, le=6000, description="Most recent returns used for GARCH estimation"),
    avp_series_points: int = Query(500, ge=10, le=5000, description="Recent observations returned in historicalSeries"),
    avp_chart_max_points: int = Query(400, ge=10, le=2000, description="Max points of the full-history volatility chart"),
) -> AsymmetricVolatilityParams:
    try:
        return AsymmetricVolatilityParams(
            return_type=avp_return_type,
            lookback_days=avp_lookback_days,
            vol_window=avp_vol_window,
            acf_max_lag=avp_acf_max_lag,
            shock_horizon=avp_shock_horizon,
            shock_threshold_sigma=avp_shock_threshold_sigma,
            annualization_factor=avp_annualization_factor,
            garch_enabled=avp_garch_enabled,
            garch_model=avp_garch_model,
            garch_max_observations=avp_garch_max_observations,
            series_points=avp_series_points,
            chart_max_points=avp_chart_max_points,
        )
    except ValidationError as exc:
        raise _validation_error(exc) from exc


def fed_params(
    fed_lookback_years: int = Query(5, ge=1, le=40, description="Years of Treasury-yield history"),
    fed_pe_basis: Literal["trailing", "forward"] = Query("trailing", description="Which ETF-level P/E to invert"),
    fed_neutral_band_pct: float = Query(0.25, ge=0, le=5, description="|spread| (percentage points) below which yields are 'approximately equal'"),
    fed_chart_max_points: int = Query(400, ge=10, le=2000, description="Max points in chartData"),
    fed_include_granger: bool = Query(True, description="Include the optional Granger-causality availability block"),
) -> FedModelParams:
    try:
        return FedModelParams(
            lookback_years=fed_lookback_years,
            pe_basis=fed_pe_basis,
            neutral_band_pct=fed_neutral_band_pct,
            chart_max_points=fed_chart_max_points,
            include_granger=fed_include_granger,
        )
    except ValidationError as exc:
        raise _validation_error(exc) from exc


def mfd_params(
    mfd_growth_period_months: int = Query(12, ge=1, le=60, description="Growth window in months (12 = year over year)"),
    mfd_lookback_years: int = Query(10, ge=2, le=40, description="Years of monthly history"),
    mfd_divergence_threshold_pct: float = Query(5.0, ge=0, le=100, description="|divergence| (percentage points) above which a signal is raised"),
    mfd_m2_series: Literal["M2SL", "M2NS"] = Query("M2SL", description="FRED M2 series (SL = seasonally adjusted)"),
    mfd_max_history_points: int = Query(240, ge=12, le=600, description="Max monthly points returned in history"),
) -> MoneyFlowDivergenceParams:
    try:
        return MoneyFlowDivergenceParams(
            growth_period_months=mfd_growth_period_months,
            lookback_years=mfd_lookback_years,
            divergence_threshold_pct=mfd_divergence_threshold_pct,
            m2_series=mfd_m2_series,
            max_history_points=mfd_max_history_points,
        )
    except ValidationError as exc:
        raise _validation_error(exc) from exc


def _parse_compare_returns(raw: str | None) -> list[float]:
    if not raw:
        return []
    values: list[float] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(float(part))
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=f"cg_compare_returns: '{part}' is not a number"
            ) from exc
    return values


def cg_params(
    cg_initial_investment: float = Query(0.0, ge=0, le=1e12, description="Starting amount (0 is allowed)"),
    cg_target_amount: float | None = Query(None, gt=0, le=1e13, description="Optional goal amount"),
    cg_annual_return: float = Query(7.0, gt=-100, le=100, description="Expected nominal annual return in percent (7 = 7 %)"),
    cg_annual_contribution: float = Query(0.0, ge=0, le=1e11, description="Total added per year, split over cg_contribution_frequency (0 is allowed)"),
    cg_years: int = Query(10, ge=1, le=100, description="Investment duration in years"),
    cg_contribution_frequency: ContributionFrequency = Query("annual", description="annual | semi_annual | quarterly | monthly"),
    cg_compounding_frequency: CompoundingFrequency = Query("annual", description="annual | semi_annual | quarterly | monthly | daily"),
    cg_contribution_timing: ContributionTiming = Query("end", description="end = payments at the end of each period, start = at the start"),
    cg_compare_returns: str | None = Query(None, description="Optional comma-separated extra annual returns (%) to compare, at most 5, e.g. 5,9"),
) -> CompoundGrowthParams:
    try:
        return CompoundGrowthParams(
            initial_investment=cg_initial_investment,
            target_amount=cg_target_amount,
            annual_return=cg_annual_return,
            annual_contribution=cg_annual_contribution,
            years=cg_years,
            contribution_frequency=cg_contribution_frequency,
            compounding_frequency=cg_compounding_frequency,
            contribution_timing=cg_contribution_timing,
            compare_returns=_parse_compare_returns(cg_compare_returns),
        )
    except ValidationError as exc:
        raise _validation_error(exc) from exc


def ic_params(
    ic_expiration: str | None = Query(None, description="Option expiration YYYY-MM-DD (default: the listed expiry closest to ic_target_dte)"),
    ic_underlying_price: float | None = Query(None, gt=0, description="Underlying price (default: latest stored close)"),
    ic_long_put_strike: float | None = Query(None, gt=0, description="Lower put strike (bought)"),
    ic_short_put_strike: float | None = Query(None, gt=0, description="Higher put strike (sold)"),
    ic_short_call_strike: float | None = Query(None, gt=0, description="Lower call strike (sold)"),
    ic_long_call_strike: float | None = Query(None, gt=0, description="Higher call strike (bought)"),
    ic_long_put_premium: float | None = Query(None, ge=0, description="Premium per share; omit to use the market quote"),
    ic_short_put_premium: float | None = Query(None, ge=0, description="Premium per share; omit to use the market quote"),
    ic_short_call_premium: float | None = Query(None, ge=0, description="Premium per share; omit to use the market quote"),
    ic_long_call_premium: float | None = Query(None, ge=0, description="Premium per share; omit to use the market quote"),
    ic_contracts: int = Query(1, ge=1, le=100_000, description="Number of contracts"),
    ic_multiplier: int = Query(100, ge=1, le=10_000, description="Contract multiplier (shares per contract)"),
    ic_pricing: Literal["natural", "mid"] = Query("natural", description="natural = sell at bid / buy at ask; mid = bid/ask midpoint"),
    ic_target_dte: int = Query(30, ge=1, le=730, description="Days to expiration targeted when ic_expiration is omitted"),
    ic_short_distance_pct: float = Query(5.0, gt=0, le=50, description="Auto strike selection: short strikes at least this % away from the underlying"),
    ic_wing_width: float | None = Query(None, gt=0, description="Auto strike selection: wing width in price units (default: next listed strike)"),
    ic_payoff_points: int = Query(41, ge=5, le=401, description="Points in the payoff curve"),
) -> ShortIronCondorParams:
    try:
        return ShortIronCondorParams(
            expiration=ic_expiration,
            underlying_price=ic_underlying_price,
            long_put_strike=ic_long_put_strike,
            short_put_strike=ic_short_put_strike,
            short_call_strike=ic_short_call_strike,
            long_call_strike=ic_long_call_strike,
            long_put_premium=ic_long_put_premium,
            short_put_premium=ic_short_put_premium,
            short_call_premium=ic_short_call_premium,
            long_call_premium=ic_long_call_premium,
            contracts=ic_contracts,
            multiplier=ic_multiplier,
            pricing=ic_pricing,
            target_dte=ic_target_dte,
            short_distance_pct=ic_short_distance_pct,
            wing_width=ic_wing_width,
            payoff_points=ic_payoff_points,
        )
    except ValidationError as exc:
        raise _validation_error(exc) from exc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _select(csv: str | None) -> list[str]:
    if not csv:
        return [k for k in QUANTITATIVE_SET3_STRATEGY_KEYS if k not in OPT_IN_STRATEGY_KEYS]
    keys = [k.strip() for k in csv.split(",") if k.strip()]
    unknown = [k for k in keys if k not in QUANTITATIVE_SET3_STRATEGY_KEYS]
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unknown quantitative_set3 strategies: {', '.join(unknown)}. "
                f"Available: {', '.join(QUANTITATIVE_SET3_STRATEGY_KEYS)}"
            ),
        )
    return list(dict.fromkeys(keys))


CG_NOT_SELECTED_REASON = (
    "Not run: compound_growth_calculator is opt-in. Request it with "
    "?strategies=compound_growth_calculator and its cg_* parameters "
    "(cg_initial_investment, cg_annual_contribution, cg_annual_return, cg_years, "
    "cg_compounding_frequency, cg_contribution_frequency, cg_contribution_timing)."
)
CG_INPUT_PARAMS = ("cg_initial_investment", "cg_annual_contribution", "cg_annual_return", "cg_years")


def _missing_cg_inputs(request: Request | None, p: CompoundGrowthParams) -> str | None:
    """A projection of nothing is not a result: tell the client which inputs to supply
    instead of silently returning a zero-value calculation built from defaults."""
    if p.initial_investment > 0 or p.annual_contribution > 0:
        return None
    given = set(request.query_params) if request is not None else set()
    missing = [k for k in ("cg_initial_investment", "cg_annual_contribution") if k not in given]
    return (
        "Nothing to project: provide cg_initial_investment and/or cg_annual_contribution greater than 0 "
        f"(missing: {', '.join(missing) or 'values > 0'}). Optional: cg_annual_return (default {p.annual_return:g}), "
        f"cg_years (default {p.years}), cg_compounding_frequency, cg_contribution_frequency, cg_contribution_timing."
    )


async def _newest_price_date(db: AsyncSession, symbol: str) -> datetime.date | None:
    return await db.scalar(
        select(func.max(DailyPrice.date)).where(DailyPrice.symbol == symbol)
    )


async def _run_avp(
    db: AsyncSession, symbol: str, params: AsymmetricVolatilityParams
) -> AsymmetricVolatilityResult:
    async def run() -> AsymmetricVolatilityResult:
        newest = await _newest_price_date(db, symbol)
        if newest is None:
            return avp.unavailable_result(
                symbol, params,
                f"Price data for {symbol} has not been ingested yet. Try again shortly.",
                observations=0,
            )
        key = cache_service.strategy_cache_key(
            CATEGORY, symbol, newest.isoformat(),
            cache_service.strategy_fingerprint(AVP_STRATEGY_ID, params, avp.CALCULATION_VERSION),
        )
        cached = await cache_service.get_cached(key)
        if cached is not None:
            try:
                return AsymmetricVolatilityResult.model_validate(cached)
            except Exception:  # noqa: BLE001 - stale / incompatible entry: recompute
                logger.warning("Ignoring unreadable Set 3 cache entry %s", key)
        frame = await data_service.load_etf_price_frame(db, symbol)
        result = await asyncio.to_thread(
            avp.compute_asymmetric_volatility_persistence, symbol, frame, params
        )
        if result.calculation_status in ("ok", "partial"):
            await cache_service.set_cached(key, result.model_dump(mode="json", by_alias=False))
        return result

    return await run_isolated(
        avp.DESCRIPTOR, run,
        lambda msg: avp.unavailable_result(symbol, params, msg, status="error", error=msg),
    )


async def _run_fed(
    db: AsyncSession, meta, params: FedModelParams
) -> FedModelResult:
    symbol = meta.symbol

    async def run() -> FedModelResult:
        profile = fed.EtfProfile(
            symbol=symbol, name=meta.name, tags=tuple(meta.tags), asset_class=meta.asset_class
        )
        applicable, _ = fed.check_equity_applicability(profile)
        if not applicable:  # deterministic, no network, nothing to cache
            return await fed.run_fed_model_relative_valuation(symbol, profile, params)
        today = data_service.utc_today()
        newest = await _newest_price_date(db, symbol)
        key = cache_service.strategy_cache_key(
            CATEGORY, symbol, (newest or today).isoformat(),
            cache_service.strategy_fingerprint(
                FED_STRATEGY_ID, params, fed.CALCULATION_VERSION,
                extra={"snapshot_date": today.isoformat()},
            ),
        )
        cached = await cache_service.get_cached(key)
        if cached is not None:
            try:
                return FedModelResult.model_validate(cached)
            except Exception:  # noqa: BLE001
                logger.warning("Ignoring unreadable Set 3 cache entry %s", key)
        result = await fed.run_fed_model_relative_valuation(symbol, profile, params)
        if result.calculation_status == "ok":
            await cache_service.set_cached(
                key, result.model_dump(mode="json", by_alias=False), ttl=FED_CACHE_TTL_SECONDS
            )
        return result

    return await run_isolated(
        fed.DESCRIPTOR, run,
        lambda msg: fed.unavailable_result(symbol, params, msg, status="error", error=msg),
    )


async def _run_money_flow_divergence(
    db: AsyncSession, symbol: str, params: MoneyFlowDivergenceParams
) -> MoneyFlowDivergenceResult:
    async def run() -> MoneyFlowDivergenceResult:
        today = data_service.utc_today()
        key = cache_service.strategy_cache_key(
            CATEGORY, symbol, today.isoformat(),
            cache_service.strategy_fingerprint(
                MONEY_FLOW_DIVERGENCE_ID, params, mfd.CALCULATION_VERSION,
                extra={"snapshot_date": today.isoformat()},
            ),
        )
        cached = await cache_service.get_cached(key)
        if cached is not None:
            try:
                return MoneyFlowDivergenceResult.model_validate(cached)
            except Exception:  # noqa: BLE001
                logger.warning("Ignoring unreadable Set 3 cache entry %s", key)
        etf_prices = None
        try:  # the ETF is context only; the benchmark is always the S&P 500
            frame = await data_service.load_etf_price_frame(db, symbol)
            if frame is not None and not frame.empty:
                etf_prices = frame["price"]
        except Exception:  # noqa: BLE001
            logger.warning("MFD: no ETF price context for %s", symbol)
        result = await mfd.run_money_flow_divergence(symbol, params, etf_prices, today=today)
        if result.calculation_status == "ok":
            await cache_service.set_cached(
                key, result.model_dump(mode="json", by_alias=False), ttl=MFD_CACHE_TTL_SECONDS
            )
        return result

    return await run_isolated(
        mfd.DESCRIPTOR, run,
        lambda msg: mfd.unavailable_result(symbol, params, msg, status="error"),
    )


async def _run_short_iron_condor(
    db: AsyncSession, symbol: str, params: ShortIronCondorParams
) -> ShortIronCondorResult:
    async def run() -> ShortIronCondorResult:
        today = data_service.utc_today()
        theoretical = params.long_put_strike is not None and all(
            v is not None
            for v in (params.long_put_premium, params.short_put_premium,
                      params.short_call_premium, params.long_call_premium)
        )
        frame = None if (theoretical or params.underlying_price is not None) else (
            await data_service.load_etf_price_frame(db, symbol)
        )
        spot = spot_as_of = None
        if frame is not None and not frame.empty:
            spot = float(frame["price"].iloc[-1])
            spot_as_of = frame.index[-1].date().isoformat()
        spot_source = "latest stored adjusted close" if spot is not None else None

        key = None
        if not theoretical:
            key = cache_service.strategy_cache_key(
                CATEGORY, symbol, (spot_as_of or today.isoformat()),
                cache_service.strategy_fingerprint(
                    SHORT_IRON_CONDOR_ID, params, ic.CALCULATION_VERSION,
                    extra={"snapshot_date": today.isoformat()},
                ),
            )
            cached = await cache_service.get_cached(key)
            if cached is not None:
                try:
                    return ShortIronCondorResult.model_validate(cached)
                except Exception:  # noqa: BLE001
                    logger.warning("Ignoring unreadable Set 3 cache entry %s", key)
        result = await ic.run_short_iron_condor(
            symbol, params, spot=spot, spot_source=spot_source, spot_as_of=spot_as_of, today=today
        )
        if key is not None and result.calculation_status in ("ok", "partial"):
            await cache_service.set_cached(
                key, result.model_dump(mode="json", by_alias=False), ttl=IC_CACHE_TTL_SECONDS
            )
        return result

    return await run_isolated(
        ic.DESCRIPTOR, run,
        lambda msg: ic.unavailable_result(symbol, params, msg, status="error", error=msg),
    )


async def _run_randomized(
    db: AsyncSession, symbol: str, sim: RandomizedSimulationParams
) -> tuple[object | None, str | None]:
    """Delegate to the EXISTING Set 3 implementation (same code, cache, output)."""
    try:
        resp = await registry_router._run_category(  # noqa: SLF001 - reuse, don't fork
            CATEGORY, symbol, db, RANDOMIZED_STRATEGY_ID, {RANDOMIZED_STRATEGY_ID: sim}
        )
    except HTTPException as exc:
        return None, str(exc.detail)
    except Exception:  # noqa: BLE001 - isolation boundary
        logger.exception("Set 3 randomized_investment_simulation failed for %s", symbol)
        return None, "Computation failed; please try again later."
    reason = resp.data.unavailable.get(RANDOMIZED_STRATEGY_ID)
    return resp.data.strategies.randomized_investment_simulation, reason


async def _run_registry_strategies(
    db: AsyncSession, symbol: str, keys: list[str], params_by_key: dict[str, object]
) -> tuple[dict[str, object | None], dict[str, str]]:
    """Run registry-based strategies through the EXISTING registry router flow
    (price loading, Set 3 cache, per-strategy error isolation)."""
    try:
        resp = await registry_router._run_category(  # noqa: SLF001 - reuse, don't fork
            CATEGORY, symbol, db, ",".join(keys), params_by_key
        )
    except HTTPException as exc:
        return {k: None for k in keys}, {k: str(exc.detail) for k in keys}
    except Exception:  # noqa: BLE001 - isolation boundary
        logger.exception("Set 3 registry strategies %s failed for %s", keys, symbol)
        msg = "Computation failed; please try again later."
        return {k: None for k in keys}, {k: msg for k in keys}
    values = {k: getattr(resp.data.strategies, k) for k in keys}
    return values, {k: v for k, v in resp.data.unavailable.items() if k in keys}


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------


@router.get(
    "/{symbol}/strategies/quantitative_set3",
    response_model=ApiResponse[QuantitativeSet3ExtendedResponse],
)
async def get_quantitative_set3_with_articles(
    symbol: str,
    strategies: StrategiesQuery = None,
    sim: RandomizedSimulationParams = Depends(randomized_simulation_params),
    avp_p: AsymmetricVolatilityParams = Depends(avp_params),
    fed_p: FedModelParams = Depends(fed_params),
    bayes_p: BayesianParams = Depends(bayesian_params),
    spc_p: ControlChartParams = Depends(control_chart_params),
    ic_p: ShortIronCondorParams = Depends(ic_params),
    cg_p: CompoundGrowthParams = Depends(cg_params),
    mfd_p: MoneyFlowDivergenceParams = Depends(mfd_params),
    db: AsyncSession = Depends(get_db),
    request: Request = None,
):
    """Set 3 quantitative strategies: Randomized Investment Simulation (existing),
    Asymmetric Volatility Persistence, Fed Model Relative Valuation, Bayesian Return
    and Risk Model (``bayes_*``) and Statistical Control Chart Strategy (``spc_*``).

    Opt-in (``strategies=...``): ``short_iron_condor`` (``ic_*`` parameters; options-based, may
    query the option chain) and ``compound_growth_calculator`` (``cg_*`` parameters; a pure
    projection that needs no ETF data) and ``money_flow_divergence`` (``mfd_*`` parameters;
    M2 growth minus S&P 500 growth from FRED + ^GSPC; the benchmark is never the selected ETF)."""
    meta = resolve_meta(symbol)  # 404 for unknown symbols, as everywhere else
    selected = _select(strategies)
    out = QuantitativeSet3ExtendedStrategies()
    unavailable: dict[str, str] = {}

    # Sequential on purpose: they share one AsyncSession (not safe for concurrent use).
    # Heavy numeric work runs in worker threads inside each strategy.
    if AVP_STRATEGY_ID in selected:
        out.asymmetric_volatility_persistence = await _run_avp(db, meta.symbol, avp_p)
    if FED_STRATEGY_ID in selected:
        out.fed_model_relative_valuation = await _run_fed(db, meta, fed_p)
    if SHORT_IRON_CONDOR_ID in selected:
        out.short_iron_condor = await _run_short_iron_condor(db, meta.symbol, ic_p)
    if COMPOUND_GROWTH_ID in selected:
        try:
            out.compound_growth_calculator = await asyncio.to_thread(compound_growth.calculate, cg_p)
        except Exception:  # noqa: BLE001 - isolation boundary, like every other strategy
            logger.exception("Compound growth calculation failed")
            unavailable[COMPOUND_GROWTH_ID] = "Computation failed; please try again later."
        missing_cg = _missing_cg_inputs(request, cg_p)
        if missing_cg:
            unavailable[COMPOUND_GROWTH_ID] = missing_cg
    if MONEY_FLOW_DIVERGENCE_ID in selected:
        out.money_flow_divergence = await _run_money_flow_divergence(db, meta.symbol, mfd_p)
        if out.money_flow_divergence.calculation_status != "ok":
            reason = "; ".join(out.money_flow_divergence.warnings) or out.money_flow_divergence.data_availability.message
            if reason:
                unavailable[MONEY_FLOW_DIVERGENCE_ID] = reason
    registry_keys = [k for k in REGISTRY_STRATEGY_IDS if k in selected]
    if registry_keys:
        values, reasons = await _run_registry_strategies(
            db, meta.symbol, registry_keys,
            {BAYESIAN_STRATEGY_ID: bayes_p, CONTROL_CHART_STRATEGY_ID: spc_p},
        )
        for k, v in values.items():
            setattr(out, k, v)
        unavailable.update(reasons)
    if RANDOMIZED_STRATEGY_ID in selected:
        value, reason = await _run_randomized(db, meta.symbol, sim)
        out.randomized_investment_simulation = value  # type: ignore[assignment]
        if reason:
            unavailable[RANDOMIZED_STRATEGY_ID] = reason

    for key, res in (
        (AVP_STRATEGY_ID, out.asymmetric_volatility_persistence),
        (FED_STRATEGY_ID, out.fed_model_relative_valuation),
        (SHORT_IRON_CONDOR_ID, out.short_iron_condor),
    ):
        # No calculated numbers (unavailable / not applicable / error / partial-without-
        # core-values) -> tell the client why, same convention as the existing router.
        if res is not None and res.calculated_values is None:
            reason = res.error or res.data_availability.message
            if reason:
                unavailable[key] = reason

    data = QuantitativeSet3ExtendedResponse(
        symbol=meta.symbol,
        category=CATEGORY,
        registered_strategies=[
            Set3StrategyInfo(key=k, title=_TITLES[k]) for k in QUANTITATIVE_SET3_STRATEGY_KEYS
        ],
        strategies=out,
        unavailable=unavailable,
    )
    cg_result = out.compound_growth_calculator
    message = "; ".join(f"{k}: {v}" for k, v in unavailable.items()) or None
    if COMPOUND_GROWTH_ID not in selected and not strategies:
        # Opt-in strategy that was not requested: say why its field is null instead of
        # leaving a silent null (kept out of `message`, so default responses read as before).
        unavailable[COMPOUND_GROWTH_ID] = CG_NOT_SELECTED_REASON
        data.unavailable = unavailable
    if message is None and cg_result is not None and cg_p.target_amount is not None:
        message = cg_result.target.message
    return ApiResponse(data=data, message=message)
