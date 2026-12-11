"""
Inputs for the Dividend Stock Screener.

NO new data provider and NO new ingestion. Dividend data is read from what the
existing stock-details ingestion already stored in PostgreSQL
(``stock_fundamentals_snapshots.details_json`` -> ``dividends`` / ``market`` /
``financials``, plus the latest close from ``daily_prices``) in two batched
queries for the whole universe. Yahoo Finance (through the EXISTING
``app.scanners.yfinance_client`` and the EXISTING
``stock_details.extract_stock_details`` parser) is called live ONLY for symbols
that have no stored snapshot, bounded by ``LIVE_FALLBACK_MAX`` per scan. EODHD is
not used.

If the database cannot be read, the scan degrades to the (bounded) live path
instead of failing.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import DailyPrice, StockFundamentalsSnapshot
from app.scanners import stock_details, yfinance_client

logger = logging.getLogger(__name__)

SOURCE_DB = "database_snapshot"
SOURCE_LIVE = "live_yfinance"
PRICE_SOURCE_DB = "database_daily_prices"
PRICE_LOOKBACK_DAYS = 14
# Upper bound of live Yahoo look-ups per scan (a never-ingested universe must not
# trigger ~500 slow calls inside one request).
LIVE_FALLBACK_MAX = 40
LIVE_FALLBACK_CONCURRENCY = 6
STALE_SNAPSHOT_DAYS = 14


@dataclass(frozen=True)
class DividendInputs:
    symbol: str
    company_name: str | None = None
    sector: str | None = None
    industry: str | None = None
    current_price: float | None = None
    price_source: str | None = None
    price_date: str | None = None
    dividend_rate: float | None = None  # provider annual dividend per share
    dividend_yield_fraction: float | None = None  # provider / stored yield as a fraction
    payout_ratio_fraction: float | None = None  # provider payout ratio as a fraction
    eps_trailing: float | None = None
    earnings_growth: float | None = None  # fraction (0.05 = +5 %)
    history: list[dict] = field(default_factory=list)  # [{"ex_date": "YYYY-MM-DD", "amount": float}]
    history_limit: int = stock_details.DIVIDEND_HISTORY_LIMIT
    source: str | None = None
    fetched_at: str | None = None
    has_data: bool = False
    messages: list[str] = field(default_factory=list)


def _num(value: Any) -> float | None:
    return stock_details.num(value)


def inputs_from_details(
    symbol: str,
    details: dict | None,
    member: Any = None,
    *,
    snapshot_company: str | None = None,
    price: float | None = None,
    price_date: str | None = None,
    source: str | None = None,
    fetched_at: str | None = None,
    extra_messages: list[str] | None = None,
) -> DividendInputs:
    """Build the screener inputs from a ``details_json``-shaped dict."""
    messages = list(extra_messages or [])
    name = snapshot_company or getattr(member, "name", None)
    sector = getattr(member, "sector", None)
    industry = getattr(member, "industry", None)
    if not details:
        return DividendInputs(
            symbol=symbol, company_name=name, sector=sector, industry=industry,
            price_source=PRICE_SOURCE_DB if price is not None else None,
            current_price=price, price_date=price_date, has_data=False, messages=messages,
        )
    div = details.get("dividends") or {}
    market = details.get("market") or {}
    fin = details.get("financials") or {}
    price_source = PRICE_SOURCE_DB if price is not None else None
    if price is None:
        price = _num(market.get("current_price"))
        price_source = source if price is not None else None
    rate = _num(div.get("rate"))
    return DividendInputs(
        symbol=symbol,
        company_name=name or ((details.get("profile") or {}).get("long_name")),
        sector=sector,
        industry=industry,
        current_price=price,
        price_source=price_source,
        price_date=price_date,
        dividend_rate=rate if rate and rate > 0 else None,
        dividend_yield_fraction=_num(div.get("yield")),
        payout_ratio_fraction=_num(div.get("payout_ratio")),
        eps_trailing=_num(fin.get("eps_trailing")),
        earnings_growth=_num(fin.get("earnings_growth")),
        history=[h for h in (div.get("history") or []) if isinstance(h, dict)],
        source=source,
        fetched_at=fetched_at,
        has_data=True,
        messages=messages,
    )


def _age_days(fetched_at: datetime.datetime | None, now: datetime.datetime) -> float | None:
    if fetched_at is None:
        return None
    if fetched_at.tzinfo is None:
        fetched_at = fetched_at.replace(tzinfo=datetime.timezone.utc)
    return (now - fetched_at).total_seconds() / 86400.0


async def load_stored_inputs(db: AsyncSession, members: list) -> dict[str, DividendInputs]:
    """Stored dividend inputs for every member (two queries). Members without a usable
    stored snapshot are simply absent from the result."""
    symbols = [str(m.symbol).upper() for m in members]
    by_symbol = {str(m.symbol).upper(): m for m in members}
    if not symbols:
        return {}
    now = datetime.datetime.now(datetime.timezone.utc)

    S = StockFundamentalsSnapshot
    snap_rows = (
        await db.execute(
            select(S.symbol, S.company_name, S.details_json, S.details_schema_version, S.fetched_at)
            .where(S.symbol.in_(symbols))
        )
    ).all()

    cutoff = now.date() - datetime.timedelta(days=PRICE_LOOKBACK_DAYS)
    price_rows = (
        await db.execute(
            select(DailyPrice.symbol, DailyPrice.date, DailyPrice.close)
            .where(DailyPrice.symbol.in_(symbols), DailyPrice.date >= cutoff)
            .order_by(DailyPrice.symbol.asc(), DailyPrice.date.asc())
        )
    ).all()
    last_price: dict[str, tuple[datetime.date, float]] = {}
    for sym, date, close in price_rows:
        if close is not None and close > 0:
            last_price[sym] = (date, float(close))

    out: dict[str, DividendInputs] = {}
    for row in snap_rows:
        if row.details_schema_version is None:  # written before the stock-details ingestion
            continue
        details = stock_details.parse_details_json(row.details_json)
        if not details:
            continue
        msgs: list[str] = []
        age = _age_days(row.fetched_at, now)
        if age is not None and age > STALE_SNAPSHOT_DAYS:
            msgs.append(f"Stored dividend data is {int(age)} days old.")
        price = last_price.get(row.symbol)
        out[row.symbol] = inputs_from_details(
            row.symbol, details, by_symbol.get(row.symbol),
            snapshot_company=row.company_name,
            price=price[1] if price else None,
            price_date=price[0].isoformat() if price else None,
            source=SOURCE_DB,
            fetched_at=row.fetched_at.isoformat() if row.fetched_at else None,
            extra_messages=msgs,
        )
    return out


async def fetch_live_inputs(symbol: str, member: Any = None) -> DividendInputs:
    """Live Yahoo look-up (existing client + existing parser). Never raises."""
    try:
        info = await yfinance_client.fetch_info(symbol)
        if not stock_details.info_has_substance(info):
            return inputs_from_details(symbol, None, member, extra_messages=[
                "The data provider returned no data for this symbol."])
        dividends = await yfinance_client.fetch_dividends(symbol)
        details = stock_details.extract_stock_details(info, None, None, None, dividends)
        return inputs_from_details(
            symbol, details, member, source=SOURCE_LIVE,
            fetched_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        )
    except Exception:  # noqa: BLE001 - per-symbol isolation
        logger.warning("Live dividend lookup failed for %s", symbol, exc_info=True)
        return inputs_from_details(symbol, None, member, extra_messages=[
            "The live data provider request failed for this symbol."])


@dataclass(frozen=True)
class LoadedInputs:
    inputs: dict[str, DividendInputs]
    live_fallback_count: int = 0
    skipped_live_fallback: int = 0
    notes: list[str] = field(default_factory=list)


async def load_dividend_inputs(
    db: AsyncSession,
    members: list,
    *,
    live_fallback_max: int = LIVE_FALLBACK_MAX,
    concurrency: int = LIVE_FALLBACK_CONCURRENCY,
) -> LoadedInputs:
    """Database first; bounded live fallback for what is not stored."""
    notes: list[str] = []
    try:
        stored = await load_stored_inputs(db, members)
    except Exception:  # noqa: BLE001 - stored data is an optimisation, never a requirement
        logger.warning("Stored dividend inputs unavailable; using live data", exc_info=True)
        notes.append("Stored dividend data could not be read; inputs were fetched live (bounded).")
        stored = {}

    inputs = dict(stored)
    missing = [m for m in members if str(m.symbol).upper() not in inputs]
    to_fetch, skipped = missing[:live_fallback_max], missing[live_fallback_max:]

    if to_fetch:
        gate = asyncio.Semaphore(concurrency)

        async def one(m: Any) -> tuple[str, DividendInputs]:
            sym = str(m.symbol).upper()
            async with gate:
                return sym, await fetch_live_inputs(sym, m)

        for sym, item in await asyncio.gather(*(one(m) for m in to_fetch)):
            inputs[sym] = item
        notes.append(
            f"{len(to_fetch)} symbol(s) had no stored dividend data and were fetched live from Yahoo Finance."
        )
    for m in skipped:
        sym = str(m.symbol).upper()
        inputs[sym] = inputs_from_details(sym, None, m, extra_messages=[
            "No stored dividend data and the live-fallback limit for one scan was reached; "
            "run the stock-details ingestion (POST /api/admin/scanners/refresh) to populate it."])
    if skipped:
        notes.append(
            f"{len(skipped)} symbol(s) without stored data were skipped (live fallback limit {live_fallback_max})."
        )
    return LoadedInputs(inputs, len(to_fetch), len(skipped), notes)
