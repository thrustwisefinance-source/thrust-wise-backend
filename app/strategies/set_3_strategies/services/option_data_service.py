"""
Real option-chain access for the options-based quantitative strategies (Short Iron Condor).

The only provider wired into this backend that exposes option chains is yfinance (Yahoo
Finance); EODHD is not used. Nothing is ever fabricated: when the provider returns no
expirations, no chain, or a strike without a usable quote, ``OptionsUnavailable`` /
``None`` quotes are surfaced so the strategy can say so.

Quotes are delayed provider snapshots, not exchange-grade real-time data.
"""

from __future__ import annotations

import datetime
import logging
import math
from dataclasses import dataclass, field
from typing import Any

from app.scanners import yfinance_client

logger = logging.getLogger(__name__)

MARKET_DATA_SOURCE = "yfinance (Yahoo Finance) option chain - delayed snapshot"


class OptionsUnavailable(Exception):
    """No usable option data for the request; the message is client-safe."""


@dataclass(frozen=True)
class OptionQuote:
    strike: float
    bid: float | None = None
    ask: float | None = None
    last_price: float | None = None
    volume: int | None = None
    open_interest: int | None = None
    implied_volatility_pct: float | None = None


@dataclass
class ChainSnapshot:
    symbol: str
    expiration: str
    days_to_expiration: int
    calls: dict[float, OptionQuote] = field(default_factory=dict)
    puts: dict[float, OptionQuote] = field(default_factory=dict)
    retrieved_at: str = ""


def _num(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _int(value: Any) -> int | None:
    f = _num(value)
    return int(f) if f is not None else None


def parse_chain_frame(frame: Any) -> dict[float, OptionQuote]:
    """yfinance option DataFrame -> {strike: OptionQuote}. Bad rows are skipped."""
    quotes: dict[float, OptionQuote] = {}
    if frame is None or getattr(frame, "empty", True):
        return quotes
    for row in frame.to_dict("records"):
        strike = _num(row.get("strike"))
        if strike is None or strike <= 0:
            continue
        iv = _num(row.get("impliedVolatility"))
        quotes[round(strike, 4)] = OptionQuote(
            strike=round(strike, 4),
            bid=_num(row.get("bid")),
            ask=_num(row.get("ask")),
            last_price=_num(row.get("lastPrice")),
            volume=_int(row.get("volume")),
            open_interest=_int(row.get("openInterest")),
            implied_volatility_pct=round(iv * 100, 2) if iv is not None else None,
        )
    return quotes


def choose_expiration(
    expirations: list[str], requested: str | None, target_dte: int, today: datetime.date
) -> str:
    """The requested expiry (must be listed) or the listed one closest to ``target_dte``
    among those that have not expired."""
    future = [e for e in expirations if datetime.date.fromisoformat(e) >= today]
    if requested is not None:
        if requested in expirations:
            if datetime.date.fromisoformat(requested) < today:
                raise OptionsUnavailable(f"Expiration {requested} is in the past.")
            return requested
        nearby = ", ".join(future[:6]) or "none"
        raise OptionsUnavailable(
            f"Expiration {requested} is not listed for this symbol. "
            f"Next listed expirations: {nearby}."
        )
    if not future:
        raise OptionsUnavailable("No unexpired option expirations are listed for this symbol.")
    return min(
        future,
        key=lambda e: (abs((datetime.date.fromisoformat(e) - today).days - target_dte), e),
    )


async def load_chain(
    symbol: str, requested_expiration: str | None, target_dte: int, today: datetime.date
) -> ChainSnapshot:
    expirations = await yfinance_client.fetch_option_expirations(symbol)
    if expirations is None:
        raise OptionsUnavailable(
            "The options data provider did not respond; please try again later."
        )
    if not expirations:
        raise OptionsUnavailable(
            f"{symbol} has no listed options in the data provider, so no option chain is available."
        )
    expiration = choose_expiration(expirations, requested_expiration, target_dte, today)
    raw = await yfinance_client.fetch_option_chain(symbol, expiration)
    if raw is None:
        raise OptionsUnavailable(
            f"The option chain for {symbol} expiring {expiration} could not be retrieved; "
            "please try again later."
        )
    snap = ChainSnapshot(
        symbol=symbol,
        expiration=expiration,
        days_to_expiration=(datetime.date.fromisoformat(expiration) - today).days,
        calls=parse_chain_frame(raw.get("calls")),
        puts=parse_chain_frame(raw.get("puts")),
        retrieved_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    )
    if not snap.calls or not snap.puts:
        raise OptionsUnavailable(
            f"The option chain for {symbol} expiring {expiration} has no "
            f"{'calls' if not snap.calls else 'puts'}."
        )
    return snap
