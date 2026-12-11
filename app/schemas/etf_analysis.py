"""
Building blocks of the ETF Data Analysis fields that ``GET /api/etfs/{symbol}`` (the existing ETF
details endpoint) now also returns. Every metric carries a status that says why a value may be
``null`` (``available`` / ``static`` / ``unavailable``), where it came from and when. All fields
the details endpoint already had are unchanged.
"""

from typing import Literal

from app.schemas.common import CamelModel

MetricStatus = Literal["available", "static", "unavailable"]


class EtfMetric(CamelModel):
    value: float | None = None
    unit: str | None = None  # "USD", "%", "shares/day"
    status: MetricStatus
    source: str | None = None
    as_of: str | None = None  # ISO date
    note: str | None = None


class DatedMetric(EtfMetric):
    """A metric that also occurred on a specific date (52-week high / low)."""

    date: str | None = None


class OptionsExpirationSummary(CamelModel):
    expiration: str
    days_to_expiration: int
    call_contracts: int
    put_contracts: int
    call_open_interest: int | None = None
    put_open_interest: int | None = None
    call_volume: int | None = None
    put_volume: int | None = None
    put_call_open_interest_ratio: float | None = None
    put_call_volume_ratio: float | None = None


class OptionsAnalysis(CamelModel):
    status: Literal["available", "unavailable"]
    message: str | None = None
    source: str | None = None
    retrieved_at: str | None = None
    available_expirations: list[str] = []
    expirations_analyzed: list[OptionsExpirationSummary] = []
    total_call_contracts: int | None = None
    total_put_contracts: int | None = None
    total_call_open_interest: int | None = None
    total_put_open_interest: int | None = None
    total_call_volume: int | None = None
    total_put_volume: int | None = None
    put_call_open_interest_ratio: float | None = None
    put_call_volume_ratio: float | None = None
    interpretation_note: str = (
        "Contract counts only show how many strikes are listed; they are not a bullish or "
        "bearish sentiment indicator. Put/call open-interest and volume ratios describe "
        "positioning in the analysed expirations only and are not a trading signal."
    )
