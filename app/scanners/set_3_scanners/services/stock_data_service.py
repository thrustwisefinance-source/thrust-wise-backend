"""
Stock data for the Technical-Fundamental Composite scanner.

Uses ONLY the existing yfinance wrapper (app.scanners.yfinance_client): no new
data provider. That wrapper already bounds concurrency, retries transient
failures and returns ``None`` instead of raising.

DATABASE FIRST. ``build_db_first_fetcher`` preloads, for all requested symbols
at once (two queries, no per-symbol round trips), the stored daily closes
(``daily_prices``) and the stored fundamentals (``stock_fundamentals_snapshots``:
typed ``forward_pe`` / ``debt_to_equity_provider_value`` columns). Yahoo is called
live ONLY for a piece that is missing or too old:

* prices  -> stored closes if there are enough of them and the last bar is at most
  ``scanner_price_max_age_days`` old; otherwise live history.
* fundamentals -> stored values if the snapshot was written by the stock-details
  ingestion (``details_schema_version`` set) and is at most
  ``scanner_fundamentals_max_age_hours`` old; otherwise live ``Ticker.info``.
* if the live call then fails, older stored data is used (and labelled) rather
  than reporting the input as missing.

The scoring rules are untouched; every result states where its inputs came from
(``dataAvailability.priceSource`` / ``fundamentalsSource``).

Price history is requested with enough calendar days to yield the required
number of TRADING observations plus a warm-up buffer. (The article's original
code fetched only 5 days of prices while computing a 50-day average; that bug
is intentionally not repeated.)

Fundamental fields come from ``Ticker.info``:
* ``forwardPE``
* ``debtToEquity`` - NOTE: Yahoo reports this as a PERCENTAGE (e.g. 154.6 means
  a ratio of 1.546). It is divided by 100 here so it is comparable with the
  article's "debt-to-equity below 1" rule; the raw provider value is also
  returned. Missing / non-numeric values stay ``None`` - never 0.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import DailyPrice, StockFundamentalsSnapshot
from app.scanners import stock_details, yfinance_client
from app.scanners.set_3_scanners.services.scoring_service import (
    fetch_target_observations,
    required_price_observations,
)

logger = logging.getLogger(__name__)

CALENDAR_DAYS_PER_TRADING_DAY = 1.6  # weekends + holidays, with margin


@dataclass(frozen=True)
class StockInputs:
    symbol: str
    close: pd.Series | None
    forward_pe: float | None
    debt_to_equity: float | None  # ratio (provider percent / 100)
    debt_to_equity_provider_value: float | None
    messages: list[str] = field(default_factory=list)
    # Provenance / labelling (all optional so StockInputs(symbol, close, pe, de, raw) still works)
    forward_pe_issue: str | None = None  # "missing" | "invalid" | None (ok)
    debt_to_equity_issue: str | None = None
    price_source: str | None = None
    fundamentals_source: str | None = None
    fundamentals_as_of: str | None = None


def _finite_float(value: Any) -> float | None:
    """float(value) if finite, else None (handles None, 'Infinity', 'N/A')."""
    if isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def extract_fundamentals(info: dict | None) -> tuple[float | None, float | None, float | None]:
    """(forward_pe, debt_to_equity_ratio, debt_to_equity_provider_value)."""
    if not info:
        return None, None, None
    fpe = _finite_float(info.get("forwardPE"))
    raw_de = _finite_float(info.get("debtToEquity"))
    ratio = None if raw_de is None else raw_de / 100.0
    return fpe, ratio, raw_de


def extract_close_series(df: pd.DataFrame | None) -> pd.Series | None:
    """Clean 'Close' column -> tz-naive date-indexed Series, or None."""
    if df is None or getattr(df, "empty", True) or "Close" not in df.columns:
        return None
    close = pd.to_numeric(df["Close"], errors="coerce").astype(float)
    idx = pd.DatetimeIndex(close.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    close.index = idx.normalize()
    close = close[close.notna() & (close > 0)]
    close = close[~close.index.duplicated(keep="last")].sort_index()
    return close if len(close) else None


def fundamentals_issues(info: dict | None) -> tuple[str | None, str | None]:
    """('missing'|'invalid'|None, ...) for forwardPE and debtToEquity in a LIVE info dict."""
    if not info:
        return "missing", "missing"
    out = []
    for key in ("forwardPE", "debtToEquity"):
        kind = stock_details.classify_raw(info.get(key))
        out.append(None if kind == "ok" else kind)
    return out[0], out[1]


def _date_window(ma_period: int, rsi_period: int) -> tuple[int, datetime.date, datetime.date]:
    target = fetch_target_observations(ma_period, rsi_period)
    end = datetime.datetime.now(datetime.timezone.utc).date()
    start = end - datetime.timedelta(days=int(target * CALENDAR_DAYS_PER_TRADING_DAY) + 10)
    return target, start, end


async def _live_close(symbol: str, ma_period: int, rsi_period: int) -> pd.Series | None:
    target, start, end = _date_window(ma_period, rsi_period)
    close = extract_close_series(await yfinance_client.fetch_price_history_range(symbol, start, end))
    return close.iloc[-target:] if close is not None else None


async def fetch_stock_inputs(symbol: str, ma_period: int, rsi_period: int) -> StockInputs:
    """LIVE (yfinance-only) prices + fundamentals for one symbol. Never raises
    for provider failures; missing pieces are reported through ``messages`` / ``None``.

    This is the fallback path; see ``build_db_first_fetcher`` for the PostgreSQL-first one.
    """
    close, info = await asyncio.gather(
        _live_close(symbol, ma_period, rsi_period),
        yfinance_client.fetch_info(symbol),
    )
    fpe, de, raw_de = extract_fundamentals(info)
    fpe_issue, de_issue = fundamentals_issues(info)
    messages: list[str] = []
    if close is None:
        messages.append("The data provider returned no price history (invalid symbol or provider failure).")
    if info is None:
        messages.append("The data provider returned no fundamentals for this symbol.")
    return StockInputs(
        symbol, close, fpe, de, raw_de, messages,
        forward_pe_issue=fpe_issue, debt_to_equity_issue=de_issue,
        price_source="live_yfinance" if close is not None else None,
        fundamentals_source="live_yfinance" if info is not None else None,
        fundamentals_as_of=(
            datetime.datetime.now(datetime.timezone.utc).isoformat() if info is not None else None
        ),
    )


# ---------------------------------------------------------------------------
# PostgreSQL-first inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StoredSnapshot:
    forward_pe: float | None
    debt_to_equity_provider_value: float | None
    forward_pe_issue: str | None  # why forward_pe is NULL: "missing" | "invalid" | None
    debt_to_equity_issue: str | None
    fetched_at: datetime.datetime | None
    typed_columns_populated: bool  # written by the 0006+ ingestion (NULL then means "provider has none")

    def age_hours(self, now: datetime.datetime) -> float | None:
        if self.fetched_at is None:
            return None
        fetched = self.fetched_at if self.fetched_at.tzinfo else self.fetched_at.replace(tzinfo=datetime.timezone.utc)
        return (now - fetched).total_seconds() / 3600.0


@dataclass(frozen=True)
class StoredInputs:
    closes: dict[str, pd.Series]
    snapshots: dict[str, StoredSnapshot]


def _series_from_rows(rows: list[tuple]) -> pd.Series | None:
    if not rows:
        return None
    dates = pd.DatetimeIndex([pd.Timestamp(r[0]) for r in rows]).normalize()
    close = pd.Series([float(r[1]) for r in rows], index=dates, dtype=float)
    close = close[close.notna() & (close > 0)]
    close = close[~close.index.duplicated(keep="last")].sort_index()
    return close if len(close) else None


async def load_stored_inputs(
    db: AsyncSession, symbols: list[str], ma_period: int, rsi_period: int
) -> StoredInputs:
    """Stored closes + snapshot fundamentals for ALL symbols in two queries
    (a third, tiny one only for symbols whose typed columns are NULL, to learn
    whether that NULL means 'missing' or 'invalid')."""
    if not symbols:
        return StoredInputs({}, {})
    target, _, _ = _date_window(ma_period, rsi_period)
    cutoff = datetime.datetime.now(datetime.timezone.utc).date() - datetime.timedelta(
        days=int(target * CALENDAR_DAYS_PER_TRADING_DAY) + 10
    )

    price_rows = (
        await db.execute(
            select(DailyPrice.symbol, DailyPrice.date, DailyPrice.close)
            .where(DailyPrice.symbol.in_(symbols), DailyPrice.date >= cutoff)
            .order_by(DailyPrice.symbol.asc(), DailyPrice.date.asc())
        )
    ).all()
    grouped: dict[str, list[tuple]] = {}
    for sym, date, close in price_rows:
        grouped.setdefault(sym, []).append((date, close))
    closes = {sym: ser for sym, rows in grouped.items() if (ser := _series_from_rows(rows)) is not None}

    S = StockFundamentalsSnapshot
    snap_rows = (
        await db.execute(
            select(S.symbol, S.forward_pe, S.debt_to_equity_provider_value,
                   S.details_schema_version, S.fetched_at).where(S.symbol.in_(symbols))
        )
    ).all()
    needs_issue = [r.symbol for r in snap_rows
                   if r.details_schema_version is not None
                   and (r.forward_pe is None or r.debt_to_equity_provider_value is None)]
    issues: dict[str, dict] = {}
    if needs_issue:
        for sym, raw in (await db.execute(select(S.symbol, S.details_json).where(S.symbol.in_(needs_issue)))).all():
            parsed = stock_details.parse_details_json(raw) or {}
            issues[sym] = parsed.get("field_issues") or {}

    snapshots: dict[str, StoredSnapshot] = {}
    for r in snap_rows:
        populated = r.details_schema_version is not None
        fi = issues.get(r.symbol, {})

        def issue(value, key):
            if value is not None or not populated:
                return None
            return "invalid" if fi.get(key) == "invalid" else "missing"

        snapshots[r.symbol] = StoredSnapshot(
            forward_pe=r.forward_pe,
            debt_to_equity_provider_value=r.debt_to_equity_provider_value,
            forward_pe_issue=issue(r.forward_pe, "forward_pe"),
            debt_to_equity_issue=issue(r.debt_to_equity_provider_value, "debt_to_equity"),
            fetched_at=r.fetched_at,
            typed_columns_populated=populated,
        )
    return StoredInputs(closes, snapshots)


def build_db_first_fetcher(stored: StoredInputs):
    """A scanner ``Fetcher`` that serves from `stored` and only goes live for
    what is missing/too old (see module docstring). Safe to call concurrently:
    it only reads the preloaded, immutable `stored`."""

    async def fetch(symbol: str, ma_period: int, rsi_period: int) -> StockInputs:
        now = datetime.datetime.now(datetime.timezone.utc)
        messages: list[str] = []
        target = fetch_target_observations(ma_period, rsi_period)
        required = required_price_observations(ma_period, rsi_period)

        # ---- prices ----
        stored_close = stored.closes.get(symbol)
        close: pd.Series | None = None
        price_source: str | None = None
        stored_usable = False
        if stored_close is not None and len(stored_close) >= required:
            age_days = (now.date() - stored_close.index[-1].date()).days
            stored_usable = age_days <= settings.scanner_price_max_age_days
            if not stored_usable:
                messages.append(
                    f"Stored prices end {stored_close.index[-1].date().isoformat()} "
                    f"({age_days} days old); fetched live instead."
                )
        if stored_usable:
            close, price_source = stored_close.iloc[-target:], "database_daily_prices"

        # ---- fundamentals ----
        snap = stored.snapshots.get(symbol)
        fund_fresh = False
        if snap is not None and snap.typed_columns_populated:
            age = snap.age_hours(now)
            fund_fresh = age is not None and age <= settings.scanner_fundamentals_max_age_hours

        need_live_prices = close is None
        need_live_info = not fund_fresh
        live_close, info = await asyncio.gather(
            _live_close(symbol, ma_period, rsi_period) if need_live_prices else _none(),
            yfinance_client.fetch_info(symbol) if need_live_info else _none(),
        )

        if need_live_prices:
            if live_close is not None:
                close, price_source = live_close, "live_yfinance"
            elif stored_close is not None:
                close, price_source = stored_close.iloc[-target:], "database_daily_prices"
                messages.append(
                    "Live price history was unavailable; the last stored prices "
                    f"(through {stored_close.index[-1].date().isoformat()}) were used."
                )
            else:
                messages.append("No stored prices and the data provider returned no price history "
                                "(invalid symbol or provider failure).")

        fpe = de = raw_de = None
        fpe_issue = de_issue = None
        fund_source = fund_as_of = None
        if fund_fresh:
            fpe, raw_de = snap.forward_pe, snap.debt_to_equity_provider_value
            de = None if raw_de is None else raw_de / 100.0
            fpe_issue, de_issue = snap.forward_pe_issue, snap.debt_to_equity_issue
            fund_source = "database_snapshot"
            fund_as_of = snap.fetched_at.isoformat() if snap.fetched_at else None
        elif info is not None:
            fpe, de, raw_de = extract_fundamentals(info)
            fpe_issue, de_issue = fundamentals_issues(info)
            fund_source, fund_as_of = "live_yfinance", now.isoformat()
        elif snap is not None and snap.typed_columns_populated:
            fpe, raw_de = snap.forward_pe, snap.debt_to_equity_provider_value
            de = None if raw_de is None else raw_de / 100.0
            fpe_issue, de_issue = snap.forward_pe_issue, snap.debt_to_equity_issue
            fund_source = "database_snapshot"
            fund_as_of = snap.fetched_at.isoformat() if snap.fetched_at else None
            messages.append(
                "Live fundamentals were unavailable; the older stored snapshot "
                f"(pulled {fund_as_of}) was used."
            )
        else:
            fpe_issue = de_issue = "missing"
            messages.append("No stored fundamentals and the data provider returned none for this symbol.")

        return StockInputs(
            symbol, close, fpe, de, raw_de, messages,
            forward_pe_issue=fpe_issue, debt_to_equity_issue=de_issue,
            price_source=price_source, fundamentals_source=fund_source,
            fundamentals_as_of=fund_as_of,
        )

    return fetch


async def _none():
    return None


async def build_db_first_fetcher_for(
    db: AsyncSession, symbols: list[str], ma_period: int, rsi_period: int
):
    """Preload from PostgreSQL and return the DB-first fetcher (raises on DB failure -
    the caller falls back to the live fetcher)."""
    return build_db_first_fetcher(await load_stored_inputs(db, symbols, ma_period, rsi_period))
