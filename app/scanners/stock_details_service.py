"""
Service behind GET /api/scanners/stocks/{symbol}.

Read path (PostgreSQL is the primary source - three small indexed queries, no
N+1, no Yahoo call in the normal case):

    1. stock_universe_members  -> is this a stock we know about? (name/sector/exchange fallback)
    2. stock_fundamentals_snapshots (symbol unique index) -> details_json + typed columns
    3. daily_prices (symbol, date unique index, ~400 days) -> price/volume/52-week stats

Refresh strategy (Yahoo is used only to fill or refresh, never per request):

    snapshot missing / pre-0006 (no details_json) -> refreshed ONCE, awaited
        (bounded by stock_details_refresh_timeout_seconds), so the first view
        of a symbol has data;
    snapshot older than stock_details_ttl_hours   -> the stored data is served
        immediately and a refresh runs in the BACKGROUND (response says
        refreshStatus="refresh_scheduled" and isStale=true);
    otherwise                                      -> no provider call at all.

    Guards: one in-flight refresh per symbol (concurrent requests share it),
    a per-symbol cooldown after EVERY attempt (success or failure; in-process
    plus the snapshot's last_refresh_attempt_at so replicas respect it), and a
    failed refresh never overwrites or ages the last good data (see
    app.scanners.data._record_failed_attempt).

A symbol that is in no universe and has no snapshot is "not found" without any
provider call, so arbitrary junk in the URL cannot be used to hammer Yahoo or
to grow the table.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import re
import time

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import DailyPrice, StockFundamentalsSnapshot, StockUniverseMember
from app.scanners import data as scanner_data
from app.scanners import stock_details
from app.schemas.stock_details import StockDetailsResponse

logger = logging.getLogger(__name__)

SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,9}$")
PRICE_LOOKBACK_DAYS = 400  # > 365 so the 52-week window is fully covered

# symbol -> the single running refresh task (shared by concurrent requests)
_inflight: dict[str, asyncio.Task] = {}
# symbol -> time.monotonic() of the last provider attempt in THIS process
_last_attempt: dict[str, float] = {}


class StockNotFound(Exception):
    """The symbol is in no stock universe and has no stored snapshot."""


def normalize_symbol(symbol: str) -> str | None:
    cleaned = (symbol or "").strip().upper()
    return cleaned if SYMBOL_RE.match(cleaned) else None


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


# ---------------------------------------------------------------------------
# DB reads
# ---------------------------------------------------------------------------


async def _load_member(db: AsyncSession, symbol: str) -> StockUniverseMember | None:
    stmt = (
        select(StockUniverseMember)
        .where(StockUniverseMember.symbol == symbol)
        .order_by(StockUniverseMember.is_current.desc(), StockUniverseMember.universe.asc())
        .limit(1)
    )
    return await db.scalar(stmt)


async def _load_snapshot(
    db: AsyncSession, symbol: str, *, fresh: bool = False
) -> StockFundamentalsSnapshot | None:
    stmt = select(StockFundamentalsSnapshot).where(StockFundamentalsSnapshot.symbol == symbol)
    if fresh:  # re-read what a refresh (another session) just wrote
        stmt = stmt.execution_options(populate_existing=True)
    return await db.scalar(stmt)


async def _load_price_stats(db: AsyncSession, symbol: str, now: datetime.datetime):
    cutoff = now.date() - datetime.timedelta(days=PRICE_LOOKBACK_DAYS)
    rows = (
        await db.execute(
            select(
                DailyPrice.date,
                DailyPrice.high,
                DailyPrice.low,
                DailyPrice.close,
                DailyPrice.volume,
            )
            .where(DailyPrice.symbol == symbol, DailyPrice.date >= cutoff)
            .order_by(DailyPrice.date.asc())
        )
    ).all()
    return stock_details.compute_price_stats([tuple(r) for r in rows])


# ---------------------------------------------------------------------------
# Refresh orchestration
# ---------------------------------------------------------------------------


def _needs_refresh(snapshot: StockFundamentalsSnapshot | None, now: datetime.datetime) -> str | None:
    """'missing' (nothing usable to show), 'stale' (older than the TTL) or None."""
    if snapshot is None or not snapshot.details_json:
        return "missing"
    version = snapshot.details_schema_version or 0
    age = stock_details.snapshot_age_hours(snapshot, now)
    if version < stock_details.DETAILS_SCHEMA_VERSION or age is None or age > settings.stock_details_ttl_hours:
        return "stale"
    return None


def _cooldown_active(symbol: str, snapshot: StockFundamentalsSnapshot | None, now: datetime.datetime) -> bool:
    window = settings.stock_details_refresh_cooldown_minutes * 60
    last = _last_attempt.get(symbol)
    if last is not None and time.monotonic() - last < window:
        return True
    attempted = getattr(snapshot, "last_refresh_attempt_at", None) if snapshot is not None else None
    if attempted is not None:
        if attempted.tzinfo is None:
            attempted = attempted.replace(tzinfo=datetime.timezone.utc)
        if (now - attempted).total_seconds() < window:
            return True
    return False


async def _run_refresh(symbol: str) -> bool:
    try:
        return await scanner_data.refresh_single_symbol(symbol)
    except Exception:  # noqa: BLE001 - refresh_single_symbol should not raise; belt and braces
        logger.exception("On-demand refresh crashed for %s", symbol)
        return False
    finally:
        _last_attempt[symbol] = time.monotonic()
        _inflight.pop(symbol, None)


def _start_refresh(symbol: str) -> asyncio.Task:
    """The running refresh for `symbol`, starting one if none is in flight."""
    task = _inflight.get(symbol)
    if task is None or task.done():
        task = asyncio.create_task(_run_refresh(symbol))
        _inflight[symbol] = task  # strong reference for the task's lifetime
    return task


async def _ensure_fresh(
    db: AsyncSession,
    symbol: str,
    snapshot: StockFundamentalsSnapshot | None,
    now: datetime.datetime,
) -> tuple[StockFundamentalsSnapshot | None, str]:
    """Returns (snapshot to serve, refresh_status)."""
    need = _needs_refresh(snapshot, now)
    if need is None:
        return snapshot, "not_needed"
    if not settings.stock_details_on_demand_refresh:
        return snapshot, "disabled"
    if symbol not in _inflight and _cooldown_active(symbol, snapshot, now):
        return snapshot, "cooldown"

    task = _start_refresh(symbol)
    if need == "stale":
        return snapshot, "refresh_scheduled"  # serve what we have; the task keeps running

    try:  # nothing usable stored: wait (bounded) for the first fill
        ok = await asyncio.wait_for(
            asyncio.shield(task), timeout=settings.stock_details_refresh_timeout_seconds
        )
    except asyncio.TimeoutError:
        logger.warning("On-demand refresh for %s exceeded the timeout; continuing in background", symbol)
        return snapshot, "refresh_scheduled"
    if not ok:
        return snapshot, "refresh_failed"
    return await _load_snapshot(db, symbol, fresh=True), "refreshed"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


async def get_stock_details(db: AsyncSession, symbol: str) -> StockDetailsResponse:
    """Complete available details for one stock. `symbol` must already be normalized."""
    now = _utcnow()
    member = await _load_member(db, symbol)
    snapshot = await _load_snapshot(db, symbol)
    if member is None and snapshot is None:
        raise StockNotFound(symbol)

    snapshot, refresh_status = await _ensure_fresh(db, symbol, snapshot, now)
    price_stats = await _load_price_stats(db, symbol, now)

    return stock_details.build_stock_details(
        symbol=symbol,
        universe=member.universe if member is not None else None,
        member=member,
        snapshot=snapshot,
        price_stats=price_stats,
        now=now,
        ttl_hours=settings.stock_details_ttl_hours,
        refresh_status=refresh_status,
    )
