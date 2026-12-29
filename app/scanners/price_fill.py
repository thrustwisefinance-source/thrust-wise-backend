"""
Live fallback for universe-wide scans whose stored daily prices are missing or stale.

Stored prices (``daily_prices``) are always preferred. Stock prices are only ingested by the
scanner refresh (POST /api/admin/scanners/refresh), so on a database that never ran it a
stored-only scan would evaluate nothing. Symbols with too little or out-of-date history are
bulk-downloaded from Yahoo Finance in batches (one request set per batch, not one call per
symbol), kept in memory for an hour, and never written to the database.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import threading
import time

import pandas as pd
import yfinance as yf

from app.config import settings
from app.strategies.set_3_strategies.technical import _completed_bars

logger = logging.getLogger(__name__)

BATCH_SIZE = 100
BUDGET_SECONDS = 90.0  # no new batch is started after this
MEMORY_TTL_SECONDS = 3600
# Always download at least this much, so scans with slightly different windows share the cache.
MIN_CALENDAR_DAYS = 450

# symbol -> (fetched at, calendar days requested, series)
_memory: dict[str, tuple[float, int, pd.Series]] = {}
_download_lock = threading.Lock()  # yf.download keeps module-level state


def _download_blocking(symbols: list[str], start: datetime.date, end: datetime.date) -> dict[str, pd.Series]:
    """{symbol: adjusted close series} for the symbols Yahoo returned data for."""
    with _download_lock:
        df = yf.download(
            symbols, start=start.isoformat(), end=(end + datetime.timedelta(days=1)).isoformat(),
            auto_adjust=False, group_by="ticker", threads=True, progress=False, timeout=20,
        )
    out: dict[str, pd.Series] = {}
    if df is None or df.empty:
        return out
    for sym in symbols:
        try:
            frame = df[sym] if isinstance(df.columns, pd.MultiIndex) else df
            column = "Adj Close" if "Adj Close" in frame.columns else "Close"
            s = pd.to_numeric(frame[column], errors="coerce").dropna()
        except KeyError:
            continue
        s = s[s > 0]
        if len(s):
            idx = pd.DatetimeIndex(s.index)
            if idx.tz is not None:
                idx = idx.tz_localize(None)
            s.index = idx.normalize()
            out[sym] = s
    return out


def _needs_live(series: pd.Series | None, min_bars: int, today: datetime.date) -> bool:
    if series is None or len(series) < min_bars:
        return True
    return (today - series.index[-1].date()).days > settings.scanner_price_max_age_days


async def fill_missing_prices(
    stored: dict[str, pd.Series], symbols: list[str], *, min_bars: int, calendar_days: int
) -> tuple[dict[str, pd.Series], dict[str, int]]:
    """-> (series per symbol, {"requested", "filled", "unfilled"}). Never raises for
    provider failures: whatever could not be fetched keeps its stored series (if any)."""
    today = datetime.datetime.now(datetime.timezone.utc).date()
    calendar_days = max(calendar_days, MIN_CALENDAR_DAYS)
    result = dict(stored)
    missing = [s for s in symbols if _needs_live(stored.get(s), min_bars, today)]
    fetched: dict[str, pd.Series] = {}
    now = time.monotonic()
    todo: list[str] = []
    for sym in missing:
        hit = _memory.get(sym)
        if hit and now - hit[0] < MEMORY_TTL_SECONDS and hit[1] >= calendar_days:
            fetched[sym] = hit[2]
        else:
            todo.append(sym)

    start = today - datetime.timedelta(days=calendar_days)
    for i in range(0, len(todo), BATCH_SIZE):
        if time.monotonic() - now > BUDGET_SECONDS:
            logger.warning("Live price fill stopped at the time budget (%d symbols left)", len(todo) - i)
            break
        batch = todo[i : i + BATCH_SIZE]
        try:
            got = await asyncio.wait_for(asyncio.to_thread(_download_blocking, batch, start, today), timeout=60)
        except Exception:  # noqa: BLE001 - provider failure must not fail the scan
            logger.warning("Live price download failed for a batch of %d", len(batch), exc_info=True)
            continue
        for sym, s in got.items():
            s, _ = _completed_bars(s)
            if len(s):
                _memory[sym] = (time.monotonic(), calendar_days, s)
                fetched[sym] = s

    filled = 0
    for sym, s in fetched.items():
        old = stored.get(sym)
        if old is None or len(old) == 0 or s.index[-1] >= old.index[-1]:
            result[sym] = s
            filled += 1
    return result, {"requested": len(missing), "filled": filled, "unfilled": len(missing) - filled}
