"""
Technical Set 3 stock scanners over a price universe (pure calculation, no I/O).

* ``daily_price_momentum``  - % change of the latest price versus the price ``lookback_days``
  trading bars earlier; positive / negative classification against configurable thresholds.
* ``moving_average_crossover`` - fast / slow moving-average crossover (bullish = fast crosses
  above slow, bearish = fast crosses below slow) within the last ``crossover_lookback_bars``
  bars. The MA calculation is the one used by the ETF ``moving_average_cross`` strategy
  (``technical._moving_average``) so both agree.

Input: ``{symbol: pd.Series}`` of daily prices (date-indexed, ascending). Price basis is the
adjusted close (falls back to close) so splits / dividends never create fake moves.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.scanners.set_3_scanners.schemas.technical import (
    CrossoverRow,
    MomentumRow,
    TechnicalSummary,
)
from app.strategies.set_3_strategies.technical import _moving_average

logger = logging.getLogger(__name__)

CALCULATION_VERSION = "1.0.0"
# A symbol whose newest bar is older than this (calendar days) than the newest bar of the
# universe is treated as stale (halted / delisted / not refreshed) and not evaluated.
STALE_AFTER_DAYS = 7

MOMENTUM_METHODOLOGY = [
    "changePct = (latest price / price `lookbackDays` trading bars earlier - 1) x 100, on the adjusted close.",
    "positive when changePct >= positiveThresholdPct; negative when changePct <= -|negativeThresholdPct|; "
    "all other stocks are neutral and only returned with includeNeutral=true.",
]
CROSSOVER_METHODOLOGY = [
    "Fast and slow moving averages (SMA or EMA) are computed on the adjusted close.",
    "bullish = the fast MA moved from below to above the slow MA; bearish = from above to below. "
    "Bars where the averages are exactly equal are skipped when finding the previous ordering.",
    "A crossover is reported when it happened within the last `crossoverLookbackBars` bars "
    "(1 = on the latest bar only); the crossover date is the first bar showing the new ordering.",
]


@dataclass
class ScanOutcome:
    rows: list
    summary: TechnicalSummary
    as_of: str | None


def _r(v: float, d: int = 4) -> float:
    return round(float(v), d)


def _split(series_by_symbol: dict[str, pd.Series], min_bars: int):
    """-> (usable, insufficient, stale, as_of). A symbol is usable with >= min_bars finite
    prices and a newest bar within STALE_AFTER_DAYS of the universe's newest bar."""
    cleaned: dict[str, pd.Series] = {}
    insufficient: list[str] = []
    for sym, s in series_by_symbol.items():
        s = pd.to_numeric(s, errors="coerce").dropna()
        s = s[s > 0]
        if len(s) < min_bars:
            insufficient.append(sym)
        else:
            cleaned[sym] = s
    as_of = max((s.index[-1] for s in cleaned.values()), default=None)
    usable: dict[str, pd.Series] = {}
    stale: list[str] = []
    for sym, s in cleaned.items():
        if (as_of - s.index[-1]).days > STALE_AFTER_DAYS:
            stale.append(sym)
        else:
            usable[sym] = s
    return usable, insufficient, stale, as_of


def _iso(ts) -> str:
    return pd.Timestamp(ts).date().isoformat()


def scan_daily_price_momentum(
    series_by_symbol: dict[str, pd.Series],
    meta: dict[str, tuple[str | None, str | None]],
    *,
    lookback_days: int,
    positive_threshold_pct: float,
    negative_threshold_pct: float,
    include_neutral: bool = False,
) -> ScanOutcome:
    neg = -abs(negative_threshold_pct)
    usable, insufficient, stale, as_of = _split(series_by_symbol, lookback_days + 1)
    rows: list[MomentumRow] = []
    errors = pos = ng = 0
    for sym, s in usable.items():
        try:
            last, prev = float(s.iloc[-1]), float(s.iloc[-1 - lookback_days])
            chg = (last / prev - 1.0) * 100.0
            if not math.isfinite(chg):
                raise ValueError("non-finite change")
            if chg >= positive_threshold_pct:
                cls, thr = "positive", positive_threshold_pct
            elif chg <= neg:
                cls, thr = "negative", neg
            else:
                cls, thr = "neutral", 0.0
            if cls == "positive":
                pos += 1
            elif cls == "negative":
                ng += 1
            if cls == "neutral" and not include_neutral:
                continue
            name, sector = meta.get(sym, (None, None))
            rows.append(MomentumRow(
                symbol=sym, company_name=name, sector=sector, price=_r(last), previous_price=_r(prev),
                price_date=_iso(s.index[-1]), previous_price_date=_iso(s.index[-1 - lookback_days]),
                change=_r(last - prev), change_pct=_r(chg, 3), classification=cls,
                lookback_days=lookback_days, threshold_pct=_r(thr, 3),
            ))
        except Exception:  # noqa: BLE001 - one bad series never stops the scan
            logger.warning("Momentum scan failed for %s", sym, exc_info=True)
            errors += 1
    summary = TechnicalSummary(
        universe_size=len(series_by_symbol), evaluated=len(usable) - errors, matched=pos + ng,
        insufficient_history=len(insufficient), stale=len(stale), error=errors, positive=pos, negative=ng,
    )
    return ScanOutcome(rows, summary, _iso(as_of) if as_of is not None else None)


def detect_crossover(
    price: pd.Series, fast: int, slow: int, ma_type: str, lookback_bars: int
) -> dict | None:
    """Latest crossover within ``lookback_bars`` of the newest bar, or None."""
    f = _moving_average(price, fast, ma_type).to_numpy()
    s = _moving_average(price, slow, ma_type).to_numpy()
    valid = ~(np.isnan(f) | np.isnan(s))
    sign = np.where(valid, np.sign(f - s), np.nan)
    ordering = pd.Series(np.where(sign == 0, np.nan, sign)).ffill().to_numpy()
    prev = np.concatenate(([np.nan], ordering[:-1]))
    changed = (sign != 0) & ~np.isnan(sign)
    bull = (ordering == 1) & (prev == -1) & changed
    bear = (ordering == -1) & (prev == 1) & changed
    n = len(price)
    start = max(n - lookback_bars, 1)
    for i in range(n - 1, start - 1, -1):
        if bull[i] or bear[i]:
            return {
                "index": i, "signal": "bullish" if bull[i] else "bearish",
                "fast": float(f[n - 1]), "slow": float(s[n - 1]),
                "prev_fast": float(f[n - 2]), "prev_slow": float(s[n - 2]),
            }
    return None


def scan_moving_average_crossover(
    series_by_symbol: dict[str, pd.Series],
    meta: dict[str, tuple[str | None, str | None]],
    *,
    fast_period: int,
    slow_period: int,
    ma_type: str = "sma",
    crossover_lookback_bars: int = 1,
    signal: str = "any",
) -> ScanOutcome:
    usable, insufficient, stale, as_of = _split(series_by_symbol, slow_period + crossover_lookback_bars + 1)
    rows: list[CrossoverRow] = []
    errors = bull = bear = 0
    for sym, s in usable.items():
        try:
            hit = detect_crossover(s, fast_period, slow_period, ma_type, crossover_lookback_bars)
            if hit is None:
                continue
            if hit["signal"] == "bullish":
                bull += 1
            else:
                bear += 1
            if signal != "any" and hit["signal"] != signal:
                continue
            name, sector = meta.get(sym, (None, None))
            rows.append(CrossoverRow(
                symbol=sym, company_name=name, sector=sector, price=_r(s.iloc[-1]),
                price_date=_iso(s.index[-1]), signal=hit["signal"],
                crossover_date=_iso(s.index[hit["index"]]), bars_since_crossover=len(s) - 1 - hit["index"],
                fast_ma=_r(hit["fast"]), slow_ma=_r(hit["slow"]),
                previous_fast_ma=_r(hit["prev_fast"]), previous_slow_ma=_r(hit["prev_slow"]),
                spread_pct=_r((hit["fast"] - hit["slow"]) / hit["slow"] * 100.0, 3),
                fast_period=fast_period, slow_period=slow_period, ma_type=ma_type,
            ))
        except Exception:  # noqa: BLE001
            logger.warning("MA crossover scan failed for %s", sym, exc_info=True)
            errors += 1
    summary = TechnicalSummary(
        universe_size=len(series_by_symbol), evaluated=len(usable) - errors, matched=bull + bear,
        insufficient_history=len(insufficient), stale=len(stale), error=errors, bullish=bull, bearish=bear,
    )
    return ScanOutcome(rows, summary, _iso(as_of) if as_of is not None else None)


def history_calendar_days(min_bars: int) -> int:
    """Calendar days of stored prices that comfortably contain ``min_bars`` trading bars."""
    return int(min_bars * 7 / 5) + 21
