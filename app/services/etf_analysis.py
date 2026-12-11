"""
ETF Data Analysis: the analytics fields the existing ``GET /etfs/{symbol}`` details response did
not carry (52-week high/low, average volume, data-source labels, optional options metrics).
Returns, price, AUM and yield already exist there and are not recomputed or duplicated.

Sources
* stored ``DailyPrice`` rows (database): 52-week high / low and average volume - computed from
  stored data, no network;
* ``ETF_REGISTRY`` (static): fallback assets under management and dividend yield;
* yfinance ``Ticker.info`` (optional ``live``): ``totalAssets`` and the trailing annual dividend
  rate override the static values when present and plausible;
* yfinance option chains (optional ``include_options``): contracts / open interest / volume.

Missing data is returned as ``null`` with a status, never as ``0`` or a guess.
"""

from __future__ import annotations

import datetime
import logging
import math
from typing import Any

import pandas as pd

from app.constants import EtfStaticMeta
from app.models import DailyPrice
from app.scanners import yfinance_client
from app.schemas.etf_analysis import (
    DatedMetric,
    EtfMetric,
    OptionsAnalysis,
    OptionsExpirationSummary,
)
from app.services import analytics

logger = logging.getLogger(__name__)

STORED_SOURCE = "stored daily prices"
REGISTRY_SOURCE = "ETF registry (static reference data)"
YFINANCE_SOURCE = "yfinance (Yahoo Finance)"
OPTIONS_SOURCE = "yfinance (Yahoo Finance) option chain - delayed snapshot"
MAX_OPTION_EXPIRATIONS = 4
MAX_PLAUSIBLE_YIELD_PCT = 25.0
# A return window counts as covered when the history starts within this many days of it
COVERAGE_TOLERANCE_DAYS = 7


def _unavailable(note: str, unit: str | None = None) -> EtfMetric:
    return EtfMetric(value=None, unit=unit, status="unavailable", note=note)


def _positive(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0 else None


def _iso(ts: Any) -> str:
    return pd.Timestamp(ts).date().isoformat()


# ---------------------------------------------------------------------------
# Stored-price metrics (pure)
# ---------------------------------------------------------------------------


def _extreme(prices: list[DailyPrice], end: datetime.date, high: bool) -> DatedMetric:
    start = end - datetime.timedelta(days=365)
    window = [p for p in prices if p.date > start]
    values = [(p.high if high else p.low, p.date) for p in window
              if _positive(p.high if high else p.low) is not None]
    label = "high" if high else "low"
    if not values:
        return DatedMetric(status="unavailable", unit="USD",
                           note=f"No intraday {label} data stored for the last 52 weeks.")
    value, when = max(values) if high else min(values)
    covered_days = (end - window[0].date).days
    note = None
    if covered_days < 365 - COVERAGE_TOLERANCE_DAYS:
        note = f"Only {covered_days} days of history are stored, so this is the {label} since the first stored day."
    return DatedMetric(value=round(float(value), 2), unit="USD", status="available",
                       source=STORED_SOURCE, as_of=end.isoformat(), date=when.isoformat(), note=note)


def _average_volume(prices: list[DailyPrice], days: int, as_of: str) -> EtfMetric:
    vols = [p.volume for p in prices[-days:] if p.volume and p.volume > 0]
    if len(prices) < days or len(vols) < max(days // 2, 1):
        return _unavailable(
            f"Fewer than {days} trading days with volume are stored.", "shares/day"
        )
    return EtfMetric(value=round(sum(vols) / len(vols)), unit="shares/day", status="available",
                     source=STORED_SOURCE, as_of=as_of,
                     note=f"Mean daily volume over the last {days} stored trading days.")


def compute_stored_metrics(prices: list[DailyPrice]) -> dict:
    """52-week extremes and average volume derived from the stored price rows."""
    end = prices[-1].date
    as_of = end.isoformat()
    return {
        "high52_week": _extreme(prices, end, True),
        "low52_week": _extreme(prices, end, False),
        "average_volume30_day": _average_volume(prices, 30, as_of),
        "average_volume90_day": _average_volume(prices, 90, as_of),
    }


def _static_aum(meta: EtfStaticMeta) -> EtfMetric:
    if _positive(meta.aum_usd) is None:
        return _unavailable("No assets-under-management figure is on file.", "USD")
    return EtfMetric(value=float(meta.aum_usd), unit="USD", status="static", source=REGISTRY_SOURCE,
                     note="Static reference value, not updated daily.")


def _static_yield(meta: EtfStaticMeta) -> EtfMetric:
    if meta.dividend_yield is None or not (0 <= meta.dividend_yield <= MAX_PLAUSIBLE_YIELD_PCT):
        return _unavailable("No dividend-yield figure is on file.", "%")
    return EtfMetric(value=float(meta.dividend_yield), unit="%", status="static",
                     source=REGISTRY_SOURCE, note="Static reference value, not updated daily.")


# ---------------------------------------------------------------------------
# Live overlay (yfinance info)
# ---------------------------------------------------------------------------


def apply_live_info(
    info: dict | None, price: float | None, aum: EtfMetric, div_yield: EtfMetric, today: datetime.date
) -> tuple[EtfMetric, EtfMetric, list[str]]:
    """Override the static AUM / yield with provider values when present and plausible."""
    warnings: list[str] = []
    if not info:
        warnings.append(
            "Live provider data was unavailable; assets under management and dividend yield "
            "are the static registry values."
        )
        return aum, div_yield, warnings
    total_assets = _positive(info.get("totalAssets"))
    if total_assets is not None:
        aum = EtfMetric(value=total_assets, unit="USD", status="available", source=YFINANCE_SOURCE,
                        as_of=today.isoformat(), note="Total assets reported by the data provider.")
    rate = _positive(info.get("trailingAnnualDividendRate"))
    if rate is not None and price:
        pct = rate / price * 100
        if pct <= MAX_PLAUSIBLE_YIELD_PCT:
            div_yield = EtfMetric(
                value=round(pct, 2), unit="%", status="available", source=YFINANCE_SOURCE,
                as_of=today.isoformat(),
                note=f"Trailing 12-month distributions per share ({rate:g}) divided by the latest price.",
            )
    return aum, div_yield, warnings


# ---------------------------------------------------------------------------
# Options metrics
# ---------------------------------------------------------------------------


def _total(quotes: dict, attr: str) -> int | None:
    vals = [getattr(q, attr) for q in quotes.values() if getattr(q, attr) is not None]
    return int(sum(vals)) if vals else None


def _ratio(num: int | None, den: int | None) -> float | None:
    return round(num / den, 4) if num is not None and den else None


def summarize_expiration(expiration: str, dte: int, calls: dict, puts: dict) -> OptionsExpirationSummary:
    coi, poi = _total(calls, "open_interest"), _total(puts, "open_interest")
    cv, pv = _total(calls, "volume"), _total(puts, "volume")
    return OptionsExpirationSummary(
        expiration=expiration, days_to_expiration=dte,
        call_contracts=len(calls), put_contracts=len(puts),
        call_open_interest=coi, put_open_interest=poi, call_volume=cv, put_volume=pv,
        put_call_open_interest_ratio=_ratio(poi, coi), put_call_volume_ratio=_ratio(pv, cv),
    )


def combine(summaries: list[OptionsExpirationSummary]) -> dict:
    def add(attr: str) -> int | None:
        vals = [getattr(s, attr) for s in summaries if getattr(s, attr) is not None]
        return int(sum(vals)) if vals else None

    out = {
        "total_call_contracts": add("call_contracts"), "total_put_contracts": add("put_contracts"),
        "total_call_open_interest": add("call_open_interest"),
        "total_put_open_interest": add("put_open_interest"),
        "total_call_volume": add("call_volume"), "total_put_volume": add("put_volume"),
    }
    out["put_call_open_interest_ratio"] = _ratio(out["total_put_open_interest"], out["total_call_open_interest"])
    out["put_call_volume_ratio"] = _ratio(out["total_put_volume"], out["total_call_volume"])
    return out


async def fetch_options_analysis(symbol: str, expirations_to_analyze: int, today: datetime.date) -> OptionsAnalysis:
    from app.strategies.set_3_strategies.services.option_data_service import parse_chain_frame

    expirations = await yfinance_client.fetch_option_expirations(symbol)
    if expirations is None:
        return OptionsAnalysis(status="unavailable",
                               message="The options data provider did not respond; please try again later.")
    if not expirations:
        return OptionsAnalysis(status="unavailable", source=OPTIONS_SOURCE,
                               message=f"{symbol} has no listed options in the data provider.")
    upcoming = [e for e in expirations if datetime.date.fromisoformat(e) >= today]
    if not upcoming:
        return OptionsAnalysis(status="unavailable", source=OPTIONS_SOURCE, available_expirations=expirations,
                               message="No unexpired option expirations are listed.")
    summaries: list[OptionsExpirationSummary] = []
    for exp in upcoming[: max(1, min(expirations_to_analyze, MAX_OPTION_EXPIRATIONS))]:
        raw = await yfinance_client.fetch_option_chain(symbol, exp)
        if raw is None:
            logger.warning("Option chain unavailable for %s %s", symbol, exp)
            continue
        calls, puts = parse_chain_frame(raw.get("calls")), parse_chain_frame(raw.get("puts"))
        if not calls and not puts:
            continue
        summaries.append(summarize_expiration(
            exp, (datetime.date.fromisoformat(exp) - today).days, calls, puts))
    if not summaries:
        return OptionsAnalysis(status="unavailable", source=OPTIONS_SOURCE, available_expirations=upcoming,
                               message="Option chains could not be retrieved for the nearest expirations.")
    skipped = min(expirations_to_analyze, MAX_OPTION_EXPIRATIONS) - len(summaries)
    return OptionsAnalysis(
        status="available", source=OPTIONS_SOURCE,
        message=None if skipped <= 0 else f"{skipped} of the requested expiration(s) could not be retrieved.",
        retrieved_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        available_expirations=upcoming, expirations_analyzed=summaries, **combine(summaries),
    )


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


async def build_extras(
    meta: EtfStaticMeta,
    prices: list[DailyPrice],
    *,
    live: bool,
    include_options: bool,
    options_expirations: int,
    today: datetime.date,
) -> dict:
    """Fields to merge into the ETF details payload (snake_case, JSON-ready).

    ``live`` replaces the static ``aum`` / ``dividend_yield`` with provider values when they are
    present and plausible; ``include_options`` adds the options metrics. Both are opt-in so the
    default details response needs no network."""
    extras: dict = {k: v.model_dump(mode="json", by_alias=False)
                    for k, v in compute_stored_metrics(prices).items()}
    aum, div_yield = _static_aum(meta), _static_yield(meta)
    notes: list[str] = []
    if live:
        info = await yfinance_client.fetch_info(meta.symbol)
        aum, div_yield, notes = apply_live_info(info, float(prices[-1].adjusted_close), aum, div_yield, today)
    if aum.value is not None:
        extras["aum"] = aum.value
    if div_yield.value is not None:
        extras["dividend_yield"] = div_yield.value
    extras["aum_source"] = aum.source if aum.status != "unavailable" else None
    extras["dividend_yield_source"] = div_yield.source if div_yield.status != "unavailable" else None
    if include_options:
        extras["options"] = (
            await fetch_options_analysis(meta.symbol, options_expirations, today)
        ).model_dump(mode="json", by_alias=False)
    extras["data_notes"] = notes
    return extras
