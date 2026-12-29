import datetime
import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.constants import BENCHMARK_SYMBOL, ETF_REGISTRY, FILTER_CATEGORIES
from app.database import get_db
from app.routers.deps import load_prices, require_prices, resolve_meta
from app.schemas import ApiResponse, EtfDetails, EtfQuote, EtfSnapshot, PerformancePoint
from app.services import analytics, cache, etf_analysis, etf_holdings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/etfs", tags=["etfs"])

# Enough history for a 30-point sparkline plus previous-close change
SNAPSHOT_LOOKBACK_ROWS = 40


@router.get("", response_model=ApiResponse[list[EtfSnapshot]])
async def list_etfs(
    category: str | None = Query(default=None, description="Explorer filter chip"),
    db: AsyncSession = Depends(get_db),
):
    """ETF Explorer cards, optionally filtered by chip (Equity, Gold, ...)."""
    # Validate category against known filter chips
    if category and category not in FILTER_CATEGORIES:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown category '{category}'. Valid values: {', '.join(FILTER_CATEGORIES)}",
        )

    cache_key = f"tw:v1:snapshot:all:{category or 'All'}"
    cached = await cache.get_json(cache_key)
    if cached is not None:
        return ApiResponse(data=cached)

    snapshots = []
    skipped: list[str] = []
    for symbol, meta in ETF_REGISTRY.items():
        if category and category != "All" and category not in meta.tags:
            continue
        prices = await load_prices(db, symbol, limit=SNAPSHOT_LOOKBACK_ROWS)
        if not prices:
            skipped.append(symbol)
            logger.warning("No price data for %s — omitting from Explorer list", symbol)
            continue
        snapshots.append(analytics.compute_snapshot(meta, prices))

    message = None
    if skipped:
        message = (
            f"Price data unavailable for {', '.join(skipped)}; omitted from results"
        )

    await cache.set_json(cache_key, snapshots)
    return ApiResponse(data=snapshots, message=message)


# Live provider fields (AUM, yield) and option quotes move during the day, so those variants
# of the details payload are cached briefly.
DETAILS_EXTENDED_CACHE_TTL_SECONDS = 900


@router.get("/{symbol}", response_model=ApiResponse[EtfDetails])
async def get_etf_details(
    symbol: str,
    live: bool = Query(False, description="Refresh assets under management and dividend yield from the data provider (falls back to the static registry values)"),
    include_options: bool = Query(False, description="Add options metrics: expirations, put/call contracts, open interest and volume"),
    options_expirations: int = Query(1, ge=1, le=etf_analysis.MAX_OPTION_EXPIRATIONS, description="How many of the nearest expirations the options metrics cover"),
    include_holdings: bool = Query(False, description="Add `holdingsExplorer`: the complete portfolio (symbol, company, weight, shares, market value, reporting date) from the latest SEC N-PORT filing"),
    holdings_limit: int = Query(5000, ge=1, le=5000, description="Max holdings rows returned in `holdingsExplorer` (totals always cover the whole portfolio)"),
    holdings_offset: int = Query(0, ge=0, description="Rows to skip in `holdingsExplorer`"),
    refresh_holdings: bool = Query(False, description="Bypass the 24h holdings cache"),
    db: AsyncSession = Depends(get_db),
):
    """ETF details. Besides the existing fields (price, returns, risk metrics, holdings, ...)
    it carries the ETF Data Analysis fields: 52-week high/low, 30/90-day average volume and the
    source of ``aum`` / ``dividend_yield``; ``live`` and ``include_options`` opt in to provider data.
    ``include_holdings`` opts in to the complete holdings list (``holdingsExplorer``); the existing
    ``holdings`` (top-10) field is unchanged."""
    meta = resolve_meta(symbol)
    if include_holdings:
        base = await get_etf_details(
            symbol, live=live, include_options=include_options, options_expirations=options_expirations,
            include_holdings=False, holdings_limit=holdings_limit, holdings_offset=holdings_offset,
            refresh_holdings=False, db=db,
        )
        data = dict(base.data) if isinstance(base.data, dict) else base.data.model_dump(by_alias=False)
        try:
            payload = await etf_holdings.get_holdings(meta.symbol, refresh=refresh_holdings)
        except Exception:  # noqa: BLE001 - holdings must never break the ETF details response
            logger.warning("Holdings explorer failed for %s", meta.symbol, exc_info=True)
            payload = etf_holdings.unavailable_payload(meta.symbol, "Holdings could not be retrieved; try again later.")
        data["holdings_explorer"] = etf_holdings.paginate(payload, holdings_limit, holdings_offset)
        return ApiResponse(data=data)

    extended = live or include_options
    cache_key = f"tw:v1:details:{meta.symbol}"
    if extended:
        cache_key += f":x:{int(live)}:{options_expirations if include_options else 0}"
    cached = await cache.get_json(cache_key)
    if cached is not None:
        return ApiResponse(data=cached)

    prices = await load_prices(db, meta.symbol)
    require_prices(prices, meta.symbol)
    benchmark = (
        prices
        if meta.symbol == BENCHMARK_SYMBOL
        else await load_prices(db, BENCHMARK_SYMBOL)
    )

    details = analytics.compute_details(meta, prices, benchmark)
    details.update(
        await etf_analysis.build_extras(
            meta, prices, live=live, include_options=include_options,
            options_expirations=options_expirations,
            today=datetime.datetime.now(datetime.timezone.utc).date(),
        )
    )
    if extended:
        await cache.set_json(cache_key, details, ttl=DETAILS_EXTENDED_CACHE_TTL_SECONDS)
    else:
        await cache.set_json(cache_key, details)
    return ApiResponse(data=details)


@router.get("/{symbol}/quote", response_model=ApiResponse[EtfQuote])
async def get_etf_quote(symbol: str, db: AsyncSession = Depends(get_db)):
    meta = resolve_meta(symbol)

    cache_key = f"tw:v1:quote:{meta.symbol}"
    cached = await cache.get_json(cache_key)
    if cached is not None:
        return ApiResponse(data=cached)

    prices = await load_prices(db, meta.symbol, limit=2)
    require_prices(prices, meta.symbol)

    quote = analytics.compute_quote(meta, prices)
    await cache.set_json(cache_key, quote)
    return ApiResponse(data=quote)


@router.get(
    "/{symbol}/performance",
    response_model=ApiResponse[dict[str, list[PerformancePoint]]],
)
async def get_etf_performance(symbol: str, db: AsyncSession = Depends(get_db)):
    """Chart series grouped by range: {"1M": [...], ..., "5Y": [...]}."""
    meta = resolve_meta(symbol)

    cache_key = f"tw:v1:performance:{meta.symbol}"
    cached = await cache.get_json(cache_key)
    if cached is not None:
        return ApiResponse(data=cached)

    prices = await load_prices(db, meta.symbol)
    require_prices(prices, meta.symbol)

    series = analytics.compute_performance_series(prices)
    await cache.set_json(cache_key, series)
    return ApiResponse(data=series)
