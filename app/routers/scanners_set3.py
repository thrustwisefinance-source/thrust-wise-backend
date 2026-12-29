"""
Set 3 stock scanner endpoints (separate from the ETF strategies and from the
CANSLIM scanner router, neither of which is modified).

    GET /api/scanners/quantitative_set3?scanner=technical_fundamental_composite_scoring|dividend_stock_screener

Technical-Fundamental Composite Scoring: each stock gets a 0-4 score from four
independent conditions plus a separate "RSI below 30" flag. The endpoint works
like the CANSLIM scanner: it loads the stock universe (S&P 500) from the
database and scores every member automatically - there is no request body and
no symbol selection. A failure for one symbol never prevents the others from
being processed.

The previous ``POST /api/scanners/quantitative_set3`` (explicit symbol list)
was replaced by the GET above (same path); the scoring formulas are unchanged.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
import pandas as pd
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.scanners import universe as scanner_universe
from app.scanners.set_3_scanners.quantitative import dividend_screener as divs
from app.scanners.set_3_scanners.quantitative import technical_fundamental_composite as tfcs
from app.scanners.set_3_scanners.schemas.technical import (
    DAILY_PRICE_MOMENTUM_ID,
    MA_CROSSOVER_ID,
    CrossoverRow,
    MomentumRow,
    TechnicalFilters,
    TechnicalScanResponse,
)
from app.scanners.set_3_scanners.technical import technical_scanners as tech
from app.models import DailyPrice
from app.scanners.set_3_scanners.schemas.dividend import (
    DividendScreenerResponse,
    DividendStockResult,
)
from app.scanners import data as scanner_data
from app.scanners import price_fill
from app.scanners.set_3_scanners.schemas.quantitative import (
    GREENBLATT_SCANNER_ID,
    CompositeFilters,
    CompositeScanResponse,
    GreenblattExcludedStock,
    GreenblattFilters,
    GreenblattScanResponse,
    GreenblattSummary,
    Pagination,
    RankedStockScore,
    ScannerRequest,
)
from app.scanners.set_3_scanners.services import (
    cache_service,
    dividend_data_service,
    stock_data_service,
)
from app.schemas.common import ApiResponse
from app.schemas.strategy import MagicFormulaRow
from app.services import strategies as magic_formula_engine

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/scanners", tags=["scanners-set3"])

DEFAULT_UNIVERSE = "sp500"
MAX_PAGE_SIZE = 500

# One in-flight whole-universe scan per cache key (prevents a stampede of identical scans).
_scan_locks: dict[str, asyncio.Lock] = {}


def _lock_for(key: str) -> asyncio.Lock:
    lock = _scan_locks.get(key)
    if lock is None:
        lock = _scan_locks[key] = asyncio.Lock()
    return lock


def _validation_message(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc'])}: {e['msg'].removeprefix('Value error, ')}"
        for e in exc.errors()
    )


async def _build_fetcher(db: AsyncSession, symbols: list[str], req: ScannerRequest, notes: list[str]):
    """PostgreSQL first: one batched read of stored prices + fundamentals for every symbol;
    Yahoo is only called per symbol for what is missing or too old. If the database is
    unreachable the scan degrades to live-only behaviour instead of failing."""
    try:
        return await stock_data_service.build_db_first_fetcher_for(
            db, symbols, req.ma_period, req.rsi_period
        )
    except Exception:  # noqa: BLE001 - stored data is an optimisation, never a requirement
        logger.warning("Stored scanner inputs unavailable; falling back to live provider data", exc_info=True)
        notes.append("Stored price/fundamental data could not be read; all inputs were fetched live.")
        return None


async def _run_composite_scan(
    db: AsyncSession, source, req: ScannerRequest
) -> dict:
    """The expensive part: score the whole universe. Returns a JSON-able dict that is cached."""
    members = await scanner_universe.get_stock_universe(db, source.key)
    if not members:
        raise HTTPException(
            status_code=503,
            detail=(
                f"The '{source.key}' universe has not been ingested yet. "
                "Trigger a refresh via POST /api/admin/scanners/refresh."
            ),
        )
    notes: list[str] = []
    symbols = [str(m.symbol).upper() for m in members]
    fetcher = await _build_fetcher(db, symbols, req, notes)
    ranked, summary, params, as_of = await tfcs.scan_universe(
        members, req, fetcher=fetcher, universe=source.key
    )
    return {
        "as_of": as_of,
        "universe_size": len(members),
        "parameters": params.model_dump(mode="json", by_alias=False),
        "summary": summary.model_dump(mode="json", by_alias=False),
        "results": [r.model_dump(mode="json", by_alias=False) for r in ranked],
        "notes": notes,
        "data_updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


async def _composite_response(
    db: AsyncSession,
    *,
    universe: str,
    ma_period: int,
    rsi_period: int,
    rsi_upper_threshold: float,
    rsi_opportunity_threshold: float,
    forward_pe_threshold: float,
    debt_to_equity_threshold: float,
    min_score: int | None,
    only_complete: bool,
    sector: str | None,
    industry: str | None,
    sort: str,
    limit: int,
    offset: int,
    use_cache: bool,
) -> ApiResponse[CompositeScanResponse]:
    """Score EVERY stock of the universe (default S&P 500) with the Technical-Fundamental
    Composite Scoring methodology and return them ranked, with the technical / fundamental
    sub-scores, per-condition breakdowns and data-availability information.

    Same automatic pattern as ``GET /api/scanners/canslim``: the universe is read from the
    database, inputs come from PostgreSQL first (Yahoo Finance only for missing / stale
    pieces), one stock failing never fails the scan, and results are paginated.
    Screening analytics only - not investment advice.
    """
    source = scanner_universe.get_universe_source(universe)
    if source is None:
        raise HTTPException(status_code=404, detail=f"Unknown universe: {universe}")
    try:
        req = ScannerRequest(
            universe=source.key,
            ma_period=ma_period,
            rsi_period=rsi_period,
            rsi_upper_threshold=rsi_upper_threshold,
            rsi_opportunity_threshold=rsi_opportunity_threshold,
            forward_pe_threshold=forward_pe_threshold,
            debt_to_equity_threshold=debt_to_equity_threshold,
            use_cache=use_cache,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=_validation_message(exc)) from exc

    params = tfcs.effective_parameters(req)
    fingerprint = cache_service.scanner_fingerprint(
        tfcs.SCANNER_ID + ":universe", params, tfcs.CALCULATION_VERSION
    )
    as_of = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    key = cache_service.scanner_cache_key("quantitative_universe", source.key, as_of, fingerprint)

    scan = await cache_service.get_cached(key) if use_cache else None
    if scan is None:
        async with _lock_for(key):
            scan = await cache_service.get_cached(key) if use_cache else None
            if scan is None:
                scan = await _run_composite_scan(db, source, req)
                if use_cache:
                    clean = scan["summary"]["error"] == 0 and scan["summary"]["unavailable"] == 0
                    await cache_service.set_cached(
                        key, scan,
                        cache_service.TTL_COMPLETE_SECONDS if clean else cache_service.TTL_PARTIAL_SECONDS,
                    )

    results = [RankedStockScore.model_validate(r) for r in scan["results"]]
    if min_score is not None:
        results = [r for r in results if r.total_score is not None and r.total_score >= min_score]
    if only_complete:
        results = [r for r in results if r.score_complete]
    if sector:
        results = [r for r in results if (r.sector or "").lower() == sector.lower()]
    if industry:
        results = [r for r in results if (r.industry or "").lower() == industry.lower()]
    if sort == "symbol":
        results.sort(key=lambda r: r.symbol)

    total = len(results)
    page = results[offset : offset + limit]
    data = CompositeScanResponse.model_validate(
        {
            "calculation_version": tfcs.CALCULATION_VERSION,
            "as_of": scan["as_of"],
            "universe": source.key,
            "universe_label": source.label,
            "universe_size": scan["universe_size"],
            "parameters": scan["parameters"],
            "filters_applied": CompositeFilters(
                min_score=min_score, only_complete=only_complete, sector=sector,
                industry=industry, sort=sort,
            ),
            "pagination": Pagination(
                total=total, limit=limit, offset=offset, returned=len(page),
                has_more=offset + len(page) < total,
            ),
            "results": page,
            "summary": scan["summary"],
            "notes": list(scan.get("notes", [])) + tfcs.NOTES + tfcs.UNIVERSE_NOTES,
            "data_updated_at": scan.get("data_updated_at"),
        }
    )
    failed = data.summary.error + data.summary.unavailable
    message = (
        f"{failed} of {data.summary.requested} symbol(s) could not be scored; "
        "see each result's error / dataAvailability."
        if failed
        else None
    )
    return ApiResponse(data=data, message=message)


# ---------------------------------------------------------------------------
# Dividend Stock Screener
# ---------------------------------------------------------------------------

DIVIDEND_CACHE_TTL_SECONDS = 1800
_SUSTAINABILITY_VALUES = ("strong", "adequate", "weak", "at_risk", "unknown")
_CUT_RISK_VALUES = ("low", "moderate", "high", "unknown")


def _csv_choice(raw: str | None, allowed: tuple[str, ...], name: str) -> list[str]:
    if not raw:
        return []
    values = [v.strip().lower() for v in raw.split(",") if v.strip()]
    bad = [v for v in values if v not in allowed]
    if bad:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid {name}: {', '.join(bad)}. Allowed: {', '.join(allowed)}",
        )
    return list(dict.fromkeys(values))


async def _run_dividend_scan(db: AsyncSession, source) -> dict:
    members = await scanner_universe.get_stock_universe(db, source.key)
    if not members:
        raise HTTPException(
            status_code=503,
            detail=(
                f"The '{source.key}' universe has not been ingested yet. "
                "Trigger a refresh via POST /api/admin/scanners/refresh."
            ),
        )
    loaded = await dividend_data_service.load_dividend_inputs(db, members)
    results = divs.scan_universe(members, loaded.inputs)
    summary = divs.summarize(
        results,
        live_fallback_count=loaded.live_fallback_count,
        skipped_live_fallback=loaded.skipped_live_fallback,
    )
    return {
        "as_of": datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
        "universe_size": len(members),
        "summary": summary.model_dump(mode="json", by_alias=False),
        "results": [r.model_dump(mode="json", by_alias=False) for r in results],
        "notes": loaded.notes,
        "data_updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


async def _dividend_response(
    db: AsyncSession,
    *,
    universe: str,
    min_yield: float | None,
    max_payout_ratio: float | None,
    min_dividend_growth: float | None,
    min_consistency_years: int | None,
    dividend_payers_only: bool,
    sustainability: str | None,
    cut_risk: str | None,
    sector: str | None,
    sort: str,
    limit: int,
    offset: int,
    use_cache: bool,
) -> ApiResponse[DividendScreenerResponse]:
    """Dividend Stock Screener over the S&P 500 universe.

    Every stock is analysed automatically (yield, annual dividend, payout ratio, growth,
    consistency, frequency, sustainability, cut risk) and given an overall 0-100 dividend
    score that is NOT based on yield alone (see ``methodology``). Filters are applied on top
    of the scored universe; ``rank`` is the stock's rank in the whole universe.
    Screening analytics only - not investment advice.
    """
    source = scanner_universe.get_universe_source(universe)
    if source is None:
        raise HTTPException(status_code=404, detail=f"Unknown universe: {universe}")
    spec = divs.FilterSpec(
        min_yield=min_yield,
        max_payout_ratio=max_payout_ratio,
        min_dividend_growth=min_dividend_growth,
        min_consistency_years=min_consistency_years,
        dividend_payers_only=dividend_payers_only,
        sustainability=_csv_choice(sustainability, _SUSTAINABILITY_VALUES, "sustainability"),
        cut_risk=_csv_choice(cut_risk, _CUT_RISK_VALUES, "cut_risk"),
        sector=sector,
        sort=sort,
    )

    as_of = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    fingerprint = cache_service.scanner_fingerprint(divs.SCANNER_ID, {}, divs.CALCULATION_VERSION)
    key = cache_service.scanner_cache_key("dividend_universe", source.key, as_of, fingerprint)
    scan = await cache_service.get_cached(key) if use_cache else None
    if scan is None:
        async with _lock_for(key):
            scan = await cache_service.get_cached(key) if use_cache else None
            if scan is None:
                scan = await _run_dividend_scan(db, source)
                if use_cache:
                    await cache_service.set_cached(key, scan, DIVIDEND_CACHE_TTL_SECONDS)

    all_results = [DividendStockResult.model_validate(r) for r in scan["results"]]
    filtered, excluded_by = divs.apply_filters(all_results, spec)
    total = len(filtered)
    page = filtered[offset : offset + limit]
    data = DividendScreenerResponse.model_validate(
        {
            "calculation_version": divs.CALCULATION_VERSION,
            "as_of": scan["as_of"],
            "universe": source.key,
            "universe_label": source.label,
            "universe_size": scan["universe_size"],
            "filters_applied": divs.filters_model(spec, excluded_by),
            "pagination": Pagination(
                total=total, limit=limit, offset=offset, returned=len(page),
                has_more=offset + len(page) < total,
            ),
            "results": page,
            "summary": scan["summary"],
            "methodology": divs.METHODOLOGY,
            "notes": list(scan.get("notes", [])) + divs.NOTES,
            "data_updated_at": scan.get("data_updated_at"),
        }
    )
    s = data.summary
    unscored = s.unavailable + s.error
    message = (
        f"{unscored} of {s.requested} symbol(s) have no usable dividend data; "
        "see each result's dataAvailability."
        if unscored
        else None
    )
    return ApiResponse(data=data, message=message)


# ---------------------------------------------------------------------------
# Greenblatt Magic Formula scanner
#
# Reuses the existing Magic Formula implementation (app.services.strategies:
# compute_magic_formula_metrics / rank_magic_formula / screen_magic_formula) and the existing
# candidate builder (app.scanners.data.build_magic_formula_candidate). The universe is read from
# the database, ranked ONCE as a whole and cached; limit / offset only slice that ranked list.
# ---------------------------------------------------------------------------

GREENBLATT_CALCULATION_VERSION = "1.0.0"
GREENBLATT_CACHE_TTL_SECONDS = 900
_GREENBLATT_SORT_KEYS = {
    "symbol": lambda r: str(r.symbol),
    "earnings_yield": lambda r: (r.earnings_yield_rank is None, r.earnings_yield_rank or 0, str(r.symbol)),
    "return_on_capital": lambda r: (r.return_on_capital_rank is None, r.return_on_capital_rank or 0, str(r.symbol)),
}


async def _run_greenblatt_scan(db: AsyncSession, source) -> dict:
    """Whole-universe Magic Formula screen: one query for the members, one for all stored
    fundamentals snapshots - no per-stock queries and no provider calls. One stock that cannot be
    evaluated is excluded with a reason (screen_magic_formula isolates every candidate)."""
    members = await scanner_universe.get_stock_universe(db, source.key)
    if not members:
        raise HTTPException(
            status_code=503,
            detail=(
                f"The '{source.key}' universe has not been ingested yet. "
                "Trigger a refresh via POST /api/admin/scanners/refresh."
            ),
        )
    snapshots = await scanner_data.load_fundamentals_snapshots(db, [m.symbol for m in members])
    candidates = []
    for m in members:
        try:
            snapshot = snapshots.get(m.symbol)
            candidates.append(
                scanner_data.build_magic_formula_candidate(
                    m.symbol,
                    (snapshot.company_name if snapshot else None) or m.name,
                    (snapshot.sector if snapshot else None) or m.sector,
                    (snapshot.industry if snapshot else None) or m.industry,
                    scanner_data.valuation_inputs_from_snapshot(snapshot),
                )
            )
        except Exception:  # noqa: BLE001 - a malformed snapshot must not stop the scan
            logger.warning("Magic Formula candidate build failed for %s", m.symbol, exc_info=True)
            candidates.append(
                {"symbol": m.symbol, "company_name": m.name, "sector": m.sector,
                 "industry": m.industry, "no_data": True}
            )
    screen = await asyncio.to_thread(magic_formula_engine.screen_magic_formula, candidates, source.key)
    now = datetime.datetime.now(datetime.timezone.utc)
    return {
        "as_of": now.date().isoformat(),
        "universe_size": screen["universe_size"],
        "ranked_count": screen["ranked_count"],
        "excluded_count": screen["excluded_count"],
        "excluded_by_reason": screen["excluded_by_reason"],
        "ranked": screen["ranked"],
        "unranked": screen["unranked"],
        "data_updated_at": now.isoformat(),
    }


async def _greenblatt_response(
    db: AsyncSession,
    *,
    universe: str,
    sector: str | None,
    sort: str,
    limit: int,
    offset: int,
    use_cache: bool,
) -> ApiResponse[GreenblattScanResponse]:
    """Greenblatt Magic Formula over the whole universe (same automatic pattern as CANSLIM:
    no symbol is ever passed). Ranking uses the complete evaluated universe; pagination only
    slices the already-ranked list, so every page is consistent with every other page."""
    source = scanner_universe.get_universe_source(universe)
    if source is None:
        raise HTTPException(status_code=404, detail=f"Unknown universe: {universe}")

    as_of = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    fingerprint = cache_service.scanner_fingerprint(
        GREENBLATT_SCANNER_ID, {}, GREENBLATT_CALCULATION_VERSION
    )
    key = cache_service.scanner_cache_key("greenblatt_universe", source.key, as_of, fingerprint)
    scan = await cache_service.get_cached(key) if use_cache else None
    if scan is None:
        async with _lock_for(key):
            scan = await cache_service.get_cached(key) if use_cache else None
            if scan is None:
                scan = await _run_greenblatt_scan(db, source)
                if use_cache and scan["ranked_count"]:
                    await cache_service.set_cached(key, scan, GREENBLATT_CACHE_TTL_SECONDS)

    ranked = [MagicFormulaRow.model_validate(r) for r in scan["ranked"]]  # already in rank order
    results = ranked
    if sector:
        results = [r for r in results if (r.sector or "").lower() == sector.lower()]
    if sort != "rank":
        results = sorted(results, key=_GREENBLATT_SORT_KEYS[sort])
    total = len(results)
    page = results[offset : offset + limit]

    excluded = [
        GreenblattExcludedStock(
            symbol=r.get("symbol"), company_name=r.get("company_name"), sector=r.get("sector"),
            reason=r.get("exclusion_reason"), warnings=list(r.get("data_quality_warnings") or []),
        )
        for r in scan["unranked"]
    ]
    available = scan["ranked_count"] > 0
    reasons: list[str] = []
    if not available:
        no_data = scan["excluded_by_reason"].get("no_fundamentals_data", 0)
        reasons.append(
            "Valuation inputs (EBIT, balance sheet, enterprise value) have not been ingested yet; "
            "run a scanner fundamentals refresh (POST /api/admin/scanners/refresh)."
            if no_data == scan["universe_size"]
            else "No stock in the universe has complete, valid inputs for both factors."
        )
    notes = [
        "The whole universe is ranked once; limit/offset only page the ranked list, so rank and "
        "overallPosition never change between pages.",
        "rank order: combinedRank (earnings-yield rank + return-on-capital rank) ascending; ties are "
        "broken by earnings-yield rank, then return-on-capital rank, then symbol.",
        "Excluded stocks (financials/utilities, missing or invalid inputs, calculation errors) are "
        "listed in `excluded` with a reason and are never given fabricated values or ranks.",
    ]
    if sector:
        notes.append("A sector filter narrows the list only; ranks still refer to the whole universe.")

    data = GreenblattScanResponse(
        scan_status="complete" if available else "unavailable",
        unavailable_reasons=reasons,
        calculation_version=GREENBLATT_CALCULATION_VERSION,
        as_of=scan["as_of"],
        universe=source.key,
        universe_label=source.label,
        universe_size=scan["universe_size"],
        eligible_universe_definition=(
            f"Current members of the '{source.key}' stock universe, excluding financials and utilities "
            "and any stock with missing/invalid EBIT, enterprise value or invested capital."
        ),
        summary=GreenblattSummary(
            total_universe=scan["universe_size"],
            evaluated=scan["ranked_count"],
            excluded=scan["excluded_count"],
            excluded_by_reason=scan["excluded_by_reason"],
            ranked_total=scan["ranked_count"],
        ),
        filters_applied=GreenblattFilters(sector=sector, sort=sort),
        pagination=Pagination(
            total=total, limit=limit, offset=offset, returned=len(page),
            has_more=offset + len(page) < total,
        ),
        results=page,
        excluded=excluded,
        methodology=magic_formula_engine.MAGIC_FORMULA_METHODOLOGY,
        notes=notes,
        disclaimer=magic_formula_engine.MAGIC_FORMULA_DISCLAIMER,
        data_updated_at=scan.get("data_updated_at"),
    )
    message = (
        f"{scan['excluded_count']} of {scan['universe_size']} universe symbol(s) were excluded "
        "(see `excluded` for each reason)."
        if scan["excluded_count"] and available
        else (reasons[0] if reasons else None)
    )
    return ApiResponse(data=data, message=message)


# ---------------------------------------------------------------------------
# Technical Set 3 scanners (Daily Price Momentum, Moving Average Crossover)
#
#     GET /api/scanners/technical_set3?scanner=daily_price_momentum|moving_average_crossover
#
# Same automatic pattern as the quantitative scanners: the universe is read from the database,
# every member is evaluated, the whole result is returned in ONE response (no pagination) and
# the universe scan is cached per parameter set.
# ---------------------------------------------------------------------------

TECHNICAL_CACHE_TTL_SECONDS = 900
TechnicalScannerChoice = Literal["daily_price_momentum", "moving_average_crossover"]
MOMENTUM_SORTS = ("change_pct_desc", "change_pct_asc", "abs_change_pct", "symbol")
CROSSOVER_SORTS = ("recent", "spread_pct", "symbol")
_TECH_NAMES = {
    DAILY_PRICE_MOMENTUM_ID: "Daily Price Momentum Scanner",
    MA_CROSSOVER_ID: "Moving Average Crossover Scanner",
}


async def _load_close_series(
    db: AsyncSession, symbols: list[str], calendar_days: int
) -> dict[str, pd.Series]:
    """One lean query (symbol, date, adjusted close / close) for the recent window only."""
    cutoff = datetime.datetime.now(datetime.timezone.utc).date() - datetime.timedelta(days=calendar_days)
    rows = (
        await db.execute(
            select(DailyPrice.symbol, DailyPrice.date, DailyPrice.adjusted_close, DailyPrice.close)
            .where(DailyPrice.symbol.in_(symbols), DailyPrice.date >= cutoff)
            .order_by(DailyPrice.symbol.asc(), DailyPrice.date.asc())
        )
    ).all()
    dates: dict[str, list] = {}
    values: dict[str, list] = {}
    for sym, d, adj, close in rows:
        px = adj if adj else close
        if px:
            dates.setdefault(sym, []).append(pd.Timestamp(d))
            values.setdefault(sym, []).append(float(px))
    return {s: pd.Series(values[s], index=pd.DatetimeIndex(dates[s])) for s in values}


async def _run_technical_scan(db: AsyncSession, source, scanner: str, p: dict) -> dict:
    members = await scanner_universe.get_stock_universe(db, source.key)
    if not members:
        raise HTTPException(
            status_code=503,
            detail=(
                f"The '{source.key}' universe has not been ingested yet. "
                "Trigger a refresh via POST /api/admin/scanners/refresh."
            ),
        )
    symbols = [str(m.symbol).upper() for m in members]
    meta = {str(m.symbol).upper(): (m.name, m.sector) for m in members}
    min_bars = p["lookback_days"] + 1 if scanner == DAILY_PRICE_MOMENTUM_ID else (
        p["slow_period"] + p["crossover_lookback_bars"] + 1
    )
    # EMA needs a warm-up beyond its period to settle; keep extra history for it.
    extra = 60 if p.get("ma_type") == "ema" else 0
    calendar_days = tech.history_calendar_days(min_bars + extra)
    stored = await _load_close_series(db, symbols, calendar_days)
    # stored prices first; Yahoo only for symbols that are missing / too short / stale
    series, fill = await price_fill.fill_missing_prices(
        stored, symbols, min_bars=min_bars, calendar_days=calendar_days
    )
    series = {s: series.get(s, pd.Series(dtype=float)) for s in symbols}
    if scanner == DAILY_PRICE_MOMENTUM_ID:
        outcome = await asyncio.to_thread(
            lambda: tech.scan_daily_price_momentum(
                series, meta, lookback_days=p["lookback_days"],
                positive_threshold_pct=p["positive_threshold_pct"],
                negative_threshold_pct=p["negative_threshold_pct"],
                include_neutral=p["include_neutral"],
            )
        )
    else:
        outcome = await asyncio.to_thread(
            lambda: tech.scan_moving_average_crossover(
                series, meta, fast_period=p["fast_period"], slow_period=p["slow_period"],
                ma_type=p["ma_type"], crossover_lookback_bars=p["crossover_lookback_bars"],
                signal="any",
            )
        )
    return {
        "live_fill": fill,
        "as_of": outcome.as_of,
        "universe_size": len(members),
        "summary": outcome.summary.model_dump(mode="json", by_alias=False),
        "results": [r.model_dump(mode="json", by_alias=False) for r in outcome.rows],
        "data_updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


async def _technical_response(
    db: AsyncSession, *, scanner: str, universe: str, params: dict, sector: str | None,
    classification: str | None, signal: str | None, sort: str, use_cache: bool,
) -> ApiResponse[TechnicalScanResponse]:
    source = scanner_universe.get_universe_source(universe)
    if source is None:
        raise HTTPException(status_code=404, detail=f"Unknown universe: {universe}")
    as_of_day = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    fingerprint = cache_service.scanner_fingerprint(scanner, params, tech.CALCULATION_VERSION)
    key = cache_service.scanner_cache_key("technical_universe", source.key, as_of_day, fingerprint)
    scan = await cache_service.get_cached(key) if use_cache else None
    if scan is None:
        async with _lock_for(key):
            scan = await cache_service.get_cached(key) if use_cache else None
            if scan is None:
                scan = await _run_technical_scan(db, source, scanner, params)
                if use_cache and scan["summary"]["evaluated"]:
                    await cache_service.set_cached(key, scan, TECHNICAL_CACHE_TTL_SECONDS)

    is_momentum = scanner == DAILY_PRICE_MOMENTUM_ID
    rows = [(MomentumRow if is_momentum else CrossoverRow).model_validate(r) for r in scan["results"]]
    if sector:
        rows = [r for r in rows if (r.sector or "").lower() == sector.lower()]
    if is_momentum and classification:
        rows = [r for r in rows if r.classification == classification]
    if not is_momentum and signal and signal != "any":
        rows = [r for r in rows if r.signal == signal]
    if is_momentum:
        keys = {
            "change_pct_desc": lambda r: (-r.change_pct, r.symbol),
            "change_pct_asc": lambda r: (r.change_pct, r.symbol),
            "abs_change_pct": lambda r: (-abs(r.change_pct), r.symbol),
            "symbol": lambda r: r.symbol,
        }
    else:
        keys = {
            "recent": lambda r: (r.bars_since_crossover, r.symbol),
            "spread_pct": lambda r: (-abs(r.spread_pct), r.symbol),
            "symbol": lambda r: r.symbol,
        }
    rows.sort(key=keys[sort])

    summary = scan["summary"]
    notes = [
        "All matches are returned in one response (no pagination); `summary` counts every stock "
        "before the sector / classification / signal filters.",
        "Price basis: adjusted close. Stored daily prices are used first; symbols with missing or "
        "stale stored history are downloaded from Yahoo Finance.",
        "Stocks with too little history, or whose newest price is more than "
        f"{tech.STALE_AFTER_DAYS} days older than the universe's newest price, are counted "
        "(insufficientHistory / stale) but not evaluated.",
    ]
    fill = scan.get("live_fill") or {}
    if fill.get("requested"):
        notes.append(
            f"{fill['filled']} of {fill['requested']} symbol(s) without usable stored prices were "
            "fetched live from Yahoo Finance."
        )
    data = TechnicalScanResponse(
        scanner=scanner, scanner_name=_TECH_NAMES[scanner], calculation_version=tech.CALCULATION_VERSION,
        as_of=scan["as_of"], universe=source.key, universe_label=source.label,
        universe_size=scan["universe_size"], parameters=params,
        filters_applied=TechnicalFilters(
            sector=sector, classification=classification, signal=signal, sort=sort
        ),
        pagination=Pagination(total=len(rows), limit=len(rows), offset=0, returned=len(rows), has_more=False),
        results=rows, summary=summary,
        methodology=tech.MOMENTUM_METHODOLOGY if is_momentum else tech.CROSSOVER_METHODOLOGY,
        notes=notes, data_updated_at=scan.get("data_updated_at"),
    )
    skipped = summary["insufficient_history"] + summary["stale"] + summary["error"]
    message = (
        f"{skipped} of {scan['universe_size']} symbol(s) could not be evaluated "
        "(insufficient history, stale prices or errors); see summary."
        if skipped else None
    )
    if scan["summary"]["evaluated"] == 0:
        message = (
            "No price history is available: nothing usable is stored and Yahoo Finance returned none. "
            "Try again, or run POST /api/admin/scanners/refresh."
        )
    return ApiResponse(data=data, message=message)


@router.get("/technical_set3", response_model=ApiResponse[TechnicalScanResponse])
async def get_technical_set3_scanner(
    scanner: TechnicalScannerChoice = Query(
        "daily_price_momentum", description="Which technical scanner to run over the whole universe."
    ),
    universe: str = Query(DEFAULT_UNIVERSE, description="Stock universe key, e.g. 'sp500'."),
    sector: str | None = Query(None, description="Filter by sector (exact, case-insensitive)"),
    sort: str | None = Query(
        None,
        description=(
            "momentum: change_pct_desc (default) | change_pct_asc | abs_change_pct | symbol. "
            "crossover: recent (default) | spread_pct | symbol"
        ),
    ),
    use_cache: bool = Query(True, description="Reuse the cached universe scan of the same parameters"),
    # --- daily_price_momentum ---
    lookback_days: int = Query(1, ge=1, le=260, description="[momentum] Trading bars for the % change (1 = daily)"),
    positive_threshold_pct: float = Query(2.0, ge=0, le=1000, description="[momentum] Change >= this % is 'positive'"),
    negative_threshold_pct: float = Query(2.0, ge=0, le=1000, description="[momentum] Change <= -this % is 'negative' (magnitude; a leading minus is ignored)"),
    classification: Literal["positive", "negative", "neutral"] | None = Query(None, description="[momentum] Only this classification"),
    include_neutral: bool = Query(False, description="[momentum] Also return stocks that crossed neither threshold"),
    # --- moving_average_crossover ---
    fast_period: int = Query(50, ge=2, le=400, description="[crossover] Fast moving-average period (bars)"),
    slow_period: int = Query(200, ge=3, le=1000, description="[crossover] Slow moving-average period (bars)"),
    ma_type: Literal["sma", "ema"] = Query("sma", description="[crossover] Moving-average type"),
    crossover_lookback_bars: int = Query(1, ge=1, le=60, description="[crossover] Report crossovers from the last N bars (1 = latest bar)"),
    signal: Literal["any", "bullish", "bearish"] = Query("any", description="[crossover] Only bullish / bearish crossovers"),
    db: AsyncSession = Depends(get_db),
):
    """Stock Scanner -> Technical Set 3. One GET endpoint over the whole S&P 500 universe; all
    matches come back in a single response.

    ``scanner=daily_price_momentum``: stocks whose price change over ``lookback_days`` bars is at or
    beyond the positive / negative thresholds. ``scanner=moving_average_crossover``: bullish
    (fast MA crosses above slow MA) or bearish crossovers within ``crossover_lookback_bars``.
    Screening analytics only - not investment advice.
    """
    is_momentum = scanner == DAILY_PRICE_MOMENTUM_ID
    allowed = MOMENTUM_SORTS if is_momentum else CROSSOVER_SORTS
    if sort is not None and sort not in allowed:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid sort '{sort}' for scanner '{scanner}'. Allowed: {', '.join(allowed)}",
        )
    sort = sort or allowed[0]
    if is_momentum:
        params = {
            "lookback_days": lookback_days, "positive_threshold_pct": positive_threshold_pct,
            "negative_threshold_pct": negative_threshold_pct, "include_neutral": include_neutral,
        }
    else:
        if fast_period >= slow_period:
            raise HTTPException(status_code=422, detail="fast_period must be smaller than slow_period")
        params = {
            "fast_period": fast_period, "slow_period": slow_period, "ma_type": ma_type,
            "crossover_lookback_bars": crossover_lookback_bars,
        }
    return await _technical_response(
        db, scanner=scanner, universe=universe, params=params, sector=sector,
        classification=classification, signal=signal, sort=sort, use_cache=use_cache,
    )


# ---------------------------------------------------------------------------
# The single Set 3 quantitative scanner endpoint
# ---------------------------------------------------------------------------

ScannerChoice = Literal[
    "technical_fundamental_composite_scoring", "dividend_stock_screener", "greenblatt_magic_formula"
]
COMPOSITE_SORTS = ("rank", "symbol")
DIVIDEND_SORTS = ("score", "yield", "growth", "payout", "symbol")
GREENBLATT_SORTS = ("rank", "symbol", "earnings_yield", "return_on_capital")


@router.get(
    "/quantitative_set3",
    response_model=ApiResponse[CompositeScanResponse | DividendScreenerResponse | GreenblattScanResponse],
)
async def get_quantitative_set3_scanner(
    scanner: ScannerChoice = Query(
        "technical_fundamental_composite_scoring",
        description="Which Quantitative Set 3 scanner to run. Each scans the whole universe automatically.",
    ),
    universe: str = Query(DEFAULT_UNIVERSE, description="Stock universe key, e.g. 'sp500'."),
    sector: str | None = Query(None, description="Filter by sector (exact, case-insensitive)"),
    sort: str | None = Query(
        None,
        description=(
            "composite: rank (default) | symbol. dividend: score (default) | yield | growth | payout | symbol. "
            "greenblatt: rank (default) | symbol | earnings_yield | return_on_capital"
        ),
    ),
    limit: int = Query(100, ge=1, le=MAX_PAGE_SIZE),
    offset: int = Query(0, ge=0),
    use_cache: bool = Query(True, description="Reuse the cached universe scan of the same parameters"),
    # --- technical_fundamental_composite_scoring ---
    ma_period: int = Query(50, ge=2, le=400, description="[composite] Moving-average period (days)"),
    rsi_period: int = Query(14, ge=2, le=100, description="[composite] RSI period (days)"),
    rsi_upper_threshold: float = Query(70.0, gt=0, le=100, description="[composite] RSI must be below this to score"),
    rsi_opportunity_threshold: float = Query(30.0, gt=0, lt=100, description="[composite] Separate 'RSI below' flag (adds no point)"),
    forward_pe_threshold: float = Query(20.0, gt=0, le=1000, description="[composite] Forward P/E must be below this to score"),
    debt_to_equity_threshold: float = Query(1.0, gt=0, le=100, description="[composite] Debt-to-equity must be below this to score"),
    min_score: int | None = Query(None, ge=0, le=4, description="[composite] Only stocks with at least this total score"),
    only_complete: bool = Query(False, description="[composite] Only stocks whose four conditions were all evaluated"),
    industry: str | None = Query(None, description="[composite] Filter by industry (exact, case-insensitive)"),
    # --- dividend_stock_screener ---
    min_yield: float | None = Query(None, ge=0, le=100, description="[dividend] Minimum dividend yield (%)"),
    max_payout_ratio: float | None = Query(None, gt=0, le=1000, description="[dividend] Maximum payout ratio (%)"),
    min_dividend_growth: float | None = Query(None, ge=-100, le=1000, description="[dividend] Minimum compound annual dividend growth (%)"),
    min_consistency_years: int | None = Query(None, ge=0, le=100, description="[dividend] Minimum consecutive years without a cut"),
    dividend_payers_only: bool = Query(True, description="[dividend] Only stocks that currently pay a dividend"),
    sustainability: str | None = Query(None, description="[dividend] Comma-separated: strong, adequate, weak, at_risk, unknown"),
    cut_risk: str | None = Query(None, description="[dividend] Comma-separated: low, moderate, high, unknown"),
    db: AsyncSession = Depends(get_db),
):
    """Stock Scanner -> Quantitative Set 3. One GET endpoint, no request body, no symbol list:
    the S&P 500 universe is read from the database and every eligible stock is evaluated.

    ``scanner=technical_fundamental_composite_scoring`` (default; replaces the former POST):
    0-4 composite score with technical / fundamental breakdowns, ranked.
    ``scanner=dividend_stock_screener``: dividend quality, sustainability and cut-risk screening.
    ``scanner=greenblatt_magic_formula``: Joel Greenblatt's Magic Formula - the whole universe is
    ranked once (earnings yield + return on capital); ``limit`` / ``offset`` only page the ranked list.
    Screening analytics only - not investment advice.
    """
    allowed = {
        "technical_fundamental_composite_scoring": COMPOSITE_SORTS,
        "dividend_stock_screener": DIVIDEND_SORTS,
        "greenblatt_magic_formula": GREENBLATT_SORTS,
    }[scanner]
    if sort is not None and sort not in allowed:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid sort '{sort}' for scanner '{scanner}'. Allowed: {', '.join(allowed)}",
        )
    sort = sort or allowed[0]
    if scanner == "greenblatt_magic_formula":
        return await _greenblatt_response(
            db, universe=universe, sector=sector, sort=sort, limit=limit, offset=offset,
            use_cache=use_cache,
        )
    if scanner == "dividend_stock_screener":
        return await _dividend_response(
            db, universe=universe, min_yield=min_yield, max_payout_ratio=max_payout_ratio,
            min_dividend_growth=min_dividend_growth, min_consistency_years=min_consistency_years,
            dividend_payers_only=dividend_payers_only, sustainability=sustainability,
            cut_risk=cut_risk, sector=sector, sort=sort, limit=limit, offset=offset,
            use_cache=use_cache,
        )
    return await _composite_response(
        db, universe=universe, ma_period=ma_period, rsi_period=rsi_period,
        rsi_upper_threshold=rsi_upper_threshold,
        rsi_opportunity_threshold=rsi_opportunity_threshold,
        forward_pe_threshold=forward_pe_threshold,
        debt_to_equity_threshold=debt_to_equity_threshold, min_score=min_score,
        only_complete=only_complete, sector=sector, industry=industry, sort=sort,
        limit=limit, offset=offset, use_cache=use_cache,
    )
