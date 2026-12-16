"""
Set 3 - TECHNICAL strategies.

Technical indicators, price action, moving averages, trend analysis, etc.

How to add a strategy
---------------------
1. Write a pure function `compute_<name>(ctx: Set3Context) -> dict`
   (raise Set3StrategyUnavailable when there is not enough data).
2. Register it in TECHNICAL_STRATEGIES below.
3. Add the response model + one field to TechnicalSet3Strategies in
   app/schemas/strategy_set3.py (field name == registry key).
No router change is needed.
"""

from __future__ import annotations

import datetime
import logging

import numpy as np
import pandas as pd

from app.schemas.strategy_set3 import (
    MA_CROSS_ID,
    MARKET_PROFILE_ID,
    MaCrossParams,
    MarketProfileParams,
    RsiMacdParams,
)
from app.strategies.set_3_strategies.common import (
    Set3Context,
    Set3Strategy,
    Set3StrategyUnavailable,
    rnd,
    to_jsonable,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Strategy 1: RSI-MACD Strategy
# ---------------------------------------------------------------------------
# Source: "RSI-MACD trading strategy" article. A two-indicator CONFLUENCE rule:
#
#   BUY   RSI(14) < 30  AND  MACD line > MACD signal line
#   SELL  RSI(14) > 70  AND  MACD line < MACD signal line
#   else  no signal
#
# with MACD = EMA(12) - EMA(26) and signal = EMA(9) of MACD.
#
# This is not a duplicate of the existing Set 1 / Set 2 strategies: those use
# RSI only as a pull-back filter inside "EMA50 + RSI Pullback" and MACD only as
# a stand-alone crossover indicator; neither combines the two into the rule above.
#
# The article's headline backtest return (~270 %) is NOT verified and is neither
# reproduced nor presented here. The strategy reports the indicator values, the
# current rule state and DESCRIPTIVE historical statistics only.
# ---------------------------------------------------------------------------

RSI_MACD_ID = "rsi_macd_strategy"
RSI_MACD_NAME = "RSI-MACD Strategy"
RSI_MACD_VERSION = "1.0.0"
RSI_MACD_WARMUP_BARS = 30  # bars beyond the longest indicator look-back
RSI_MACD_HORIZONS = (5, 10, 20)  # bars, descriptive forward-change statistics
RSI_MACD_MAX_SIGNAL_EVENTS = 100


def _wilder_rsi(price: pd.Series, period: int) -> pd.Series:
    """Wilder-smoothed RSI. NaN until ``period`` price changes exist; 100 when
    there were only gains in the window, 50 when the price never moved."""
    delta = price.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    return rsi.where(avg_gain.notna() & avg_loss.notna())


def _macd(price: pd.Series, fast: int, slow: int, signal: int):
    ema_fast = price.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = price.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return macd, macd_signal, macd - macd_signal


def _episode_onsets(flag: np.ndarray) -> np.ndarray:
    """Indices where a run of True values starts."""
    prev = np.concatenate(([False], flag[:-1]))
    return np.flatnonzero(flag & ~prev)


def _run_length(flag: np.ndarray, start: int) -> int:
    n = 0
    while start + n < len(flag) and flag[start + n]:
        n += 1
    return n


def _iso(ts: pd.Timestamp) -> str:
    return ts.date().isoformat()


def compute_rsi_macd_strategy(ctx: Set3Context) -> dict:
    p: RsiMacdParams = ctx.params or RsiMacdParams()
    price = ctx.prices["price"].astype(float)

    min_bars = max(p.rsi_period + 1, p.macd_slow + p.macd_signal) + RSI_MACD_WARMUP_BARS
    if len(price) < min_bars:
        raise Set3StrategyUnavailable(
            f"Only {len(price)} price bar(s) of {ctx.symbol} are available; at least "
            f"{min_bars} are needed to warm up RSI({p.rsi_period}) and "
            f"MACD({p.macd_fast},{p.macd_slow},{p.macd_signal})."
        )

    rsi = _wilder_rsi(price, p.rsi_period)
    macd, macd_sig, hist = _macd(price, p.macd_fast, p.macd_slow, p.macd_signal)
    valid = (rsi.notna() & macd.notna() & macd_sig.notna()).to_numpy()
    rsi_v, macd_v, sig_v = rsi.to_numpy(), macd.to_numpy(), macd_sig.to_numpy()

    with np.errstate(invalid="ignore"):
        oversold = valid & (rsi_v < p.rsi_oversold)
        overbought = valid & (rsi_v > p.rsi_overbought)
        above = valid & (macd_v > sig_v)
        below = valid & (macd_v < sig_v)
    buy = oversold & above
    sell = overbought & below
    n = len(price)
    prices = price.to_numpy()
    dates = price.index

    last = n - 1
    last_valid = bool(valid[last])
    if not last_valid:  # defensive: min_bars guarantees warm-up
        raise Set3StrategyUnavailable("Indicators could not be computed for the latest bar.")

    # ---- episodes, signals, descriptive forward statistics -------------------
    events: list[dict] = []
    outcomes: list[dict] = []
    onsets = {"buy": _episode_onsets(buy), "sell": _episode_onsets(sell)}
    for kind, idx in onsets.items():
        for i in idx:
            events.append(
                {
                    "date": _iso(dates[i]),
                    "signal": kind,
                    "price": rnd(prices[i], 4),
                    "rsi": rnd(rsi_v[i], 2),
                    "macd": rnd(macd_v[i], 4),
                    "macd_signal": rnd(sig_v[i], 4),
                    "consecutive_bars": _run_length(buy if kind == "buy" else sell, int(i)),
                }
            )
        for h in RSI_MACD_HORIZONS:
            ok = idx[idx + h < n]
            rets = (prices[ok + h] / prices[ok] - 1.0) * 100.0 if len(ok) else np.array([])
            outcomes.append(
                {
                    "signal": kind,
                    "horizon_bars": h,
                    "observations": int(len(rets)),
                    "mean_return_pct": rnd(rets.mean(), 3) if len(rets) else None,
                    "median_return_pct": rnd(np.median(rets), 3) if len(rets) else None,
                    "positive_share_pct": rnd((rets > 0).mean() * 100.0, 1) if len(rets) else None,
                }
            )
    events.sort(key=lambda e: e["date"])
    events = events[-RSI_MACD_MAX_SIGNAL_EVENTS:]

    def _last_date(flag: np.ndarray) -> str | None:
        idx = np.flatnonzero(flag)
        return _iso(dates[idx[-1]]) if len(idx) else None

    def _bars_since(flag: np.ndarray) -> int | None:
        idx = np.flatnonzero(flag)
        return int(last - idx[-1]) if len(idx) else None

    n_valid = int(valid.sum())
    summary = {
        "bars_evaluated": n_valid,
        "first_date": _iso(dates[np.flatnonzero(valid)[0]]),
        "last_date": _iso(dates[last]),
        "buy_signal_bars": int(buy.sum()),
        "sell_signal_bars": int(sell.sum()),
        "buy_episodes": int(len(onsets["buy"])),
        "sell_episodes": int(len(onsets["sell"])),
        "rsi_oversold_bars": int(oversold.sum()),
        "rsi_overbought_bars": int(overbought.sum()),
        "macd_above_signal_bars": int(above.sum()),
        "macd_below_signal_bars": int(below.sum()),
        "last_buy_date": _last_date(buy),
        "last_sell_date": _last_date(sell),
    }

    # ---- current state -------------------------------------------------------
    r_now, m_now, s_now = float(rsi_v[last]), float(macd_v[last]), float(sig_v[last])
    rsi_state = "oversold" if oversold[last] else "overbought" if overbought[last] else "neutral"
    macd_state = "above_signal" if above[last] else "below_signal" if below[last] else "equal"
    signal_now = "buy" if buy[last] else "sell" if sell[last] else "none"
    rsi_lbl = f"RSI({p.rsi_period})"
    current = {
        "date": _iso(dates[last]),
        "price": rnd(prices[last], 4),
        "rsi": rnd(r_now, 2),
        "macd": rnd(m_now, 4),
        "macd_signal": rnd(s_now, 4),
        "histogram": rnd(m_now - s_now, 4),
        "rsi_state": rsi_state,
        "macd_state": macd_state,
        "signal": signal_now,
        "buy_conditions": [
            {"id": "rsi_oversold", "label": f"{rsi_lbl} below {p.rsi_oversold:g}",
             "met": bool(oversold[last]), "value": rnd(r_now, 2), "threshold": p.rsi_oversold},
            {"id": "macd_above_signal", "label": "MACD above its signal line",
             "met": bool(above[last]), "value": rnd(m_now - s_now, 4), "threshold": 0.0},
        ],
        "sell_conditions": [
            {"id": "rsi_overbought", "label": f"{rsi_lbl} above {p.rsi_overbought:g}",
             "met": bool(overbought[last]), "value": rnd(r_now, 2), "threshold": p.rsi_overbought},
            {"id": "macd_below_signal", "label": "MACD below its signal line",
             "met": bool(below[last]), "value": rnd(m_now - s_now, 4), "threshold": 0.0},
        ],
        "bars_since_last_buy": _bars_since(buy),
        "bars_since_last_sell": _bars_since(sell),
    }

    # ---- chart (most recent ``series_points`` bars) --------------------------
    start = max(0, n - p.series_points)
    chart = []
    for i in range(start, n):
        chart.append(
            {
                "date": _iso(dates[i]),
                "price": rnd(prices[i], 4),
                "rsi": rnd(rsi_v[i], 2),
                "macd": rnd(macd_v[i], 4),
                "macd_signal": rnd(sig_v[i], 4),
                "histogram": rnd(macd_v[i] - sig_v[i], 4) if valid[i] else None,
                "signal": "buy" if buy[i] else "sell" if sell[i] else None,
            }
        )

    # ---- explanation ---------------------------------------------------------
    warnings: list[str] = []
    if summary["buy_episodes"] == 0:
        warnings.append(
            f"The BUY rule never triggered in the {n_valid} evaluated bars. RSI below "
            f"{p.rsi_oversold:g} usually occurs during sharp declines, when MACD tends to "
            "sit below its signal line, so the two conditions can rarely coincide."
        )
    if summary["sell_episodes"] == 0:
        warnings.append(
            f"The SELL rule never triggered in the {n_valid} evaluated bars (RSI above "
            f"{p.rsi_overbought:g} together with MACD below its signal line)."
        )
    small = [o for o in outcomes if o["observations"] < 30 and o["observations"] > 0]
    if small:
        warnings.append(
            "Fewer than 30 historical episodes back some of the forward-change statistics; "
            "treat them as anecdotal, not as evidence of an edge."
        )

    if signal_now == "none":
        summary_txt = (
            f"{rsi_lbl} is {r_now:.1f} ({rsi_state}) and MACD is "
            f"{macd_state.replace('_', ' ')} ({m_now - s_now:+.4f}); neither rule's "
            "conditions are fully met, so there is no signal."
        )
    else:
        summary_txt = (
            f"The {signal_now.upper()} rule's conditions are met: {rsi_lbl} is {r_now:.1f} "
            f"and MACD is {macd_state.replace('_', ' ')} ({m_now - s_now:+.4f})."
        )
    points = [
        f"Buy needs {rsi_lbl} < {p.rsi_oversold:g} (now {r_now:.1f}: "
        f"{'met' if oversold[last] else f'{r_now - p.rsi_oversold:.1f} points above'}) and MACD above "
        f"its signal line ({'met' if above[last] else 'not met'}).",
        f"Sell needs {rsi_lbl} > {p.rsi_overbought:g} (now {r_now:.1f}: "
        f"{'met' if overbought[last] else f'{p.rsi_overbought - r_now:.1f} points below'}) and MACD below "
        f"its signal line ({'met' if below[last] else 'not met'}).",
        f"History: {summary['buy_episodes']} buy and {summary['sell_episodes']} sell episode(s) "
        f"in {n_valid} bars.",
    ]

    return to_jsonable(
        {
            "strategy_id": RSI_MACD_ID,
            "name": RSI_MACD_NAME,
            "subcategory": "Momentum / Oscillator Confluence",
            "symbol": ctx.symbol,
            "description": (
                "Combines the RSI oscillator with the MACD trend-momentum indicator. A BUY "
                "state needs RSI below the oversold level while MACD is above its signal "
                "line; a SELL state needs RSI above the overbought level while MACD is below "
                "its signal line. Otherwise there is no signal."
            ),
            "calculation_version": RSI_MACD_VERSION,
            "calculation_status": "ok",
            "parameters": {
                "rsi_period": p.rsi_period,
                "rsi_oversold": p.rsi_oversold,
                "rsi_overbought": p.rsi_overbought,
                "macd_fast": p.macd_fast,
                "macd_slow": p.macd_slow,
                "macd_signal": p.macd_signal,
                "series_points": p.series_points,
                "price_basis": "adjusted_close",
                "rsi_method": "Wilder smoothing (alpha = 1/period)",
                "macd_method": "EMA(fast) - EMA(slow); signal = EMA(signal) of MACD (adjust=False)",
            },
            "rules": {
                "buy": f"{rsi_lbl} < {p.rsi_oversold:g} AND MACD > signal line",
                "sell": f"{rsi_lbl} > {p.rsi_overbought:g} AND MACD < signal line",
                "none": "Any other combination",
            },
            "current": current,
            "summary": summary,
            "signals": events,
            "historical_outcomes": outcomes,
            "chart_data": chart,
            "interpretation": {
                "summary": summary_txt,
                "points": points,
                "classification": {"buy": "buy_conditions_met", "sell": "sell_conditions_met",
                                   "none": "no_signal"}[signal_now],
            },
            "assumptions": [
                "Indicators are computed on adjusted close prices (dividend/split adjusted).",
                "Signals are evaluated at each bar's close; conditions are strict inequalities "
                "(RSI exactly at a threshold, or MACD exactly equal to its signal, is not a signal).",
                "Indicator values depend on the full history (EMA warm-up); the first "
                f"~{max(p.rsi_period, p.macd_slow + p.macd_signal)} bars are not evaluated.",
            ],
            "limitations": [
                "The article's reported backtest return (about 270%) is unverified and is not "
                "reproduced or implied; no return, win-rate or profit expectation is claimed.",
                "Historical forward-change figures are descriptive, use overlapping/clustered "
                "samples and ignore costs, slippage and taxes - they are not a backtest.",
                "Thresholds (30/70) and MACD periods (12/26/9) are conventional defaults, "
                "not optimised for this symbol.",
                "This is an analytical view, not an automated trading instruction.",
            ],
            "warnings": warnings,
            "notes": [
                "Episode = first bar of an uninterrupted run of bars in which the rule's "
                "conditions held; signal-bar counts include every bar of such runs.",
                "Forward changes are measured from the close of the first bar of each episode "
                "to the close N bars later (N = 5, 10, 20); 'positive share' is the percentage "
                "of episodes with a higher price N bars later.",
            ],
        }
    )


# ---------------------------------------------------------------------------
# Strategy 2: Moving Average Cross
# ---------------------------------------------------------------------------
# A SHORT moving average (default 60 days) against a LONG one (default 200 days).
#
#   bullish crossover  the short MA moves from BELOW to ABOVE the long MA
#   bearish crossover  the short MA moves from ABOVE to BELOW the long MA
#
# A crossover is an EVENT on one bar. The CURRENT relationship between the two
# averages (``current.trend``) is a state and is deliberately reported separately:
# "short MA is above long MA" is not a new bullish crossover.
#
# No look-ahead: both averages use only prices up to and including each bar, a
# crossover is dated on the first bar whose close shows the new ordering (the
# signal is only known at that close), and bars where the averages are exactly
# equal are skipped when deciding the previous ordering. Forward-change statistics
# look ahead from each crossover for DESCRIPTION only; they never feed a signal.
# Only completed daily candles are used: a bar dated today (US/Eastern) before the
# close is dropped, and results are not cached while the US market session is open.
# ---------------------------------------------------------------------------

MA_CROSS_NAME = "Moving Average Cross"
MA_CROSS_VERSION = "1.0.0"
MA_CROSS_HORIZONS = (20, 60, 120)  # bars, descriptive forward-change statistics
MARKET_CLOSE_ET = datetime.time(16, 15)  # a bar dated today is complete after this (US/Eastern)
MARKET_OPEN_ET = datetime.time(9, 30)


def _now_et() -> datetime.datetime:
    """Current US/Eastern time (module-level so tests can pin the clock)."""
    try:
        from zoneinfo import ZoneInfo

        return datetime.datetime.now(ZoneInfo("America/New_York"))
    except Exception:  # noqa: BLE001 - tz database missing: fixed EST offset is close enough
        return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-5)))


def _session_in_progress() -> bool:
    """True on a weekday between the open and the (complete-bar) cut-off in US/Eastern."""
    now = _now_et()
    return now.weekday() < 5 and MARKET_OPEN_ET <= now.time() < MARKET_CLOSE_ET


def _completed_bars(price: pd.Series) -> tuple[pd.Series, bool]:
    """Drop today's bar while the session is still running (it is not a completed candle)."""
    if len(price) == 0:
        return price, False
    now = _now_et()
    last_date = price.index[-1].date()
    if last_date == now.date() and now.time() < MARKET_CLOSE_ET:
        return price.iloc[:-1], True
    return price, False


def _moving_average(price: pd.Series, period: int, kind: str) -> pd.Series:
    if kind == "ema":
        return price.ewm(span=period, adjust=False, min_periods=period).mean()
    return price.rolling(period, min_periods=period).mean()


def _ma_cross_cacheable(_params: MaCrossParams | None) -> bool:
    return not _session_in_progress()


def compute_moving_average_cross(ctx: Set3Context) -> dict:
    p: MaCrossParams = ctx.params or MaCrossParams()
    price_all = ctx.prices["price"].astype(float)
    price, dropped_partial = _completed_bars(price_all)

    # Need the long MA on the latest bar AND on the previous bar to see a crossover.
    min_bars = p.long_period + 1
    if len(price) < min_bars:
        raise Set3StrategyUnavailable(
            f"Only {len(price)} completed daily bar(s) of {ctx.symbol} are available; at least "
            f"{min_bars} are needed to compute a {p.long_period}-day moving average on two "
            "consecutive days (and so detect a crossover)."
        )

    short = _moving_average(price, p.short_period, p.ma_type)
    long_ = _moving_average(price, p.long_period, p.ma_type)
    valid = (short.notna() & long_.notna()).to_numpy()
    s_v, l_v, prices = short.to_numpy(), long_.to_numpy(), price.to_numpy()
    dates = price.index
    n = len(price)
    last = n - 1
    if not valid[last] or not valid[last - 1]:  # defensive: min_bars guarantees both
        raise Set3StrategyUnavailable("Moving averages could not be computed for the latest bars.")

    diff = np.where(valid, s_v - l_v, np.nan)
    sign = np.sign(diff)  # +1 short above long, -1 below, 0 equal, NaN not evaluated
    # Ordering of the averages on the last bar that had a strict ordering ("equal" bars skipped).
    ordering = pd.Series(np.where(sign == 0, np.nan, sign)).ffill().to_numpy()
    prev_ordering = np.concatenate(([np.nan], ordering[:-1]))
    bullish = (ordering == 1) & (prev_ordering == -1)
    bearish = (ordering == -1) & (prev_ordering == 1)
    # Cross events are dated on the first bar showing the new ordering.
    changed = (sign != 0) & ~np.isnan(sign)
    bullish &= changed
    bearish &= changed

    idx_bull, idx_bear = np.flatnonzero(bullish), np.flatnonzero(bearish)
    event_idx = np.sort(np.concatenate([idx_bull, idx_bear]))
    events_all: list[dict] = []
    prev_i: int | None = None
    for i in event_idx:
        events_all.append(
            {
                "date": _iso(dates[i]),
                "signal": "bullish" if bullish[i] else "bearish",
                "price": rnd(prices[i], 4),
                "short_ma": rnd(s_v[i], 4),
                "long_ma": rnd(l_v[i], 4),
                "bars_since_previous_crossover": int(i - prev_i) if prev_i is not None else None,
            }
        )
        prev_i = int(i)
    events = events_all[-p.max_signals:] if p.max_signals else []
    latest = events_all[-1] if events_all else None
    bars_since = int(last - event_idx[-1]) if len(event_idx) else None

    s_now, l_now, s_prev, l_prev = float(s_v[last]), float(l_v[last]), float(s_v[last - 1]), float(l_v[last - 1])
    px = float(prices[last])
    spread = s_now - l_now
    trend = "bullish" if spread > 0 else "bearish" if spread < 0 else "neutral"
    hi, lo = max(s_now, l_now), min(s_now, l_now)
    position = "above_both" if px > hi else "below_both" if px < lo else "between"
    pct = lambda a, b: (a / b - 1.0) * 100.0  # noqa: E731
    current = {
        "date": _iso(dates[last]),
        "previous_date": _iso(dates[last - 1]),
        "close": rnd(px, 4),
        "short_ma": rnd(s_now, 4),
        "long_ma": rnd(l_now, 4),
        "previous_short_ma": rnd(s_prev, 4),
        "previous_long_ma": rnd(l_prev, 4),
        "spread": rnd(spread, 4),
        "spread_pct": rnd(spread / l_now * 100.0, 3),
        "previous_spread": rnd(s_prev - l_prev, 4),
        "trend": trend,
        "price_vs_short_ma_pct": rnd(pct(px, s_now), 3),
        "price_vs_long_ma_pct": rnd(pct(px, l_now), 3),
        "price_position": position,
        "crossover_on_latest_bar": bool(bullish[last] or bearish[last]),
        "bars_since_crossover": bars_since,
    }

    # ---- descriptive forward statistics ---------------------------------------
    outcomes: list[dict] = []
    for kind, idx in (("bullish", idx_bull), ("bearish", idx_bear)):
        for h in MA_CROSS_HORIZONS:
            ok = idx[idx + h < n]
            rets = (prices[ok + h] / prices[ok] - 1.0) * 100.0 if len(ok) else np.array([])
            outcomes.append(
                {
                    "signal": kind,
                    "horizon_bars": h,
                    "observations": int(len(rets)),
                    "mean_return_pct": rnd(rets.mean(), 3) if len(rets) else None,
                    "median_return_pct": rnd(np.median(rets), 3) if len(rets) else None,
                    "positive_share_pct": rnd((rets > 0).mean() * 100.0, 1) if len(rets) else None,
                }
            )

    first_valid = int(np.flatnonzero(valid)[0])
    n_valid = int(valid.sum())
    summary = {
        "bars_evaluated": n_valid,
        "first_date": _iso(dates[first_valid]),
        "last_date": _iso(dates[last]),
        "bullish_crossovers": int(len(idx_bull)),
        "bearish_crossovers": int(len(idx_bear)),
        "bars_bullish": int(np.nansum(sign[valid] > 0)),
        "bars_bearish": int(np.nansum(sign[valid] < 0)),
    }

    # ---- chart ----------------------------------------------------------------
    start = max(0, n - p.series_points)
    signal_at = {int(i): "bullish" for i in idx_bull} | {int(i): "bearish" for i in idx_bear}
    chart = [
        {
            "date": _iso(dates[i]),
            "price": rnd(prices[i], 4),
            "short_ma": rnd(s_v[i], 4),
            "long_ma": rnd(l_v[i], 4),
            "signal": signal_at.get(i),
        }
        for i in range(start, n)
    ]

    # ---- explanation ----------------------------------------------------------
    kind_lbl = p.ma_type.upper()
    short_lbl, long_lbl = f"{kind_lbl}({p.short_period})", f"{kind_lbl}({p.long_period})"
    rel = {"bullish": "above", "bearish": "below", "neutral": "equal to"}[trend]
    if current["crossover_on_latest_bar"]:
        what = "bullish" if bullish[last] else "bearish"
        summary_txt = (
            f"A new {what} crossover occurred on {current['date']}: {short_lbl} ({s_now:.2f}) moved "
            f"{'above' if what == 'bullish' else 'below'} {long_lbl} ({l_now:.2f})."
        )
    elif latest is not None:
        summary_txt = (
            f"No new crossover on the latest bar. {short_lbl} ({s_now:.2f}) is {rel} {long_lbl} "
            f"({l_now:.2f}); the latest crossover was {latest['signal']} on {latest['date']} "
            f"({bars_since} bars ago)."
        )
    else:
        summary_txt = (
            f"No crossover occurred in the {n_valid} evaluated bars. {short_lbl} ({s_now:.2f}) is "
            f"{rel} {long_lbl} ({l_now:.2f})."
        )
    points = [
        f"Current relationship: {short_lbl} is {rel} {long_lbl} (spread {current['spread_pct']:+.2f}% "
        "of the long average) - a state, not a new crossover.",
        f"Close {px:.2f} is {current['price_position'].replace('_', ' ')} the two averages "
        f"({current['price_vs_short_ma_pct']:+.2f}% vs short, {current['price_vs_long_ma_pct']:+.2f}% vs long).",
        f"History: {summary['bullish_crossovers']} bullish and {summary['bearish_crossovers']} bearish "
        f"crossover(s) in {n_valid} bars.",
    ]
    warnings: list[str] = []
    if len(idx_bull) + len(idx_bear) == 0:
        warnings.append(
            f"No crossover occurred between {short_lbl} and {long_lbl} in the available history."
        )
    if (len(idx_bull) < 5 or len(idx_bear) < 5) and len(event_idx) > 0:
        warnings.append(
            "Fewer than 5 historical crossovers of a kind back the forward-change statistics; "
            "treat them as anecdotal."
        )
    if dropped_partial:
        warnings.append(
            "Today's bar was excluded because the US market session had not completed; "
            "only completed daily candles are used."
        )

    return to_jsonable(
        {
            "strategy_id": MA_CROSS_ID,
            "name": MA_CROSS_NAME,
            "subcategory": "Trend / Moving Averages",
            "symbol": ctx.symbol,
            "description": (
                f"Tracks the crossover of a short ({p.short_period}-day) and a long "
                f"({p.long_period}-day) moving average. A bullish crossover is the short average "
                "moving from below to above the long average; a bearish crossover is the reverse."
            ),
            "calculation_version": MA_CROSS_VERSION,
            "calculation_status": "ok",
            "parameters": {
                "short_period": p.short_period,
                "long_period": p.long_period,
                "ma_type": p.ma_type,
                "max_signals": p.max_signals,
                "series_points": p.series_points,
                "price_basis": "adjusted_close",
                "ma_method": (
                    "simple moving average of the last N closes"
                    if p.ma_type == "sma"
                    else "exponential moving average, span N (adjust=False)"
                ),
            },
            "current": current,
            "latest_crossover": latest,
            "crossovers": events,
            "summary": summary,
            "historical_outcomes": outcomes,
            "chart_data": chart,
            "interpretation": {
                "summary": summary_txt,
                "points": points,
                "classification": (
                    ("bullish_crossover" if bullish[last] else "bearish_crossover")
                    if current["crossover_on_latest_bar"]
                    else f"{trend}_trend"
                ),
            },
            "assumptions": [
                "Averages are computed on adjusted close prices (dividend/split adjusted).",
                "Only completed daily candles are used; a crossover is dated on the first close that "
                "shows the new ordering of the averages, so no future bar influences a signal.",
                "Bars on which the averages are exactly equal are skipped when deciding the previous ordering.",
            ],
            "limitations": [
                "Moving-average crossovers lag the price and generate false signals in sideways markets.",
                "Forward-change figures are descriptive, use few and overlapping samples and ignore "
                "costs, slippage and taxes - they are not a backtest.",
                f"The {p.short_period}/{p.long_period} periods are configurable defaults, "
                "not optimised for this symbol.",
                "This is an analytical view, not an automated trading instruction.",
            ],
            "warnings": warnings,
            "notes": [
                "`current.trend` is the present ordering of the two averages; a crossover is only "
                "reported in `latestCrossover` / `crossovers`.",
                "Forward changes are measured from the close of the crossover bar to the close N bars "
                "later (N = 20, 60, 120); 'positive share' is the percentage of crossovers with a higher "
                "price N bars later.",
            ],
        }
    )


# ---------------------------------------------------------------------------
# Strategy 3: Market Profile
# ---------------------------------------------------------------------------
# Session-based auction analysis built from INTRADAY bars:
#
#   POC   Point of Control   - price level with the most volume (TPO count when
#                              the provider reports no volume)
#   VA    Value Area         - contiguous levels around the POC holding ~70 % of
#                              the session's volume; VAH / VAL are its edges
#   IB    Initial Balance    - high / low of the first 60 minutes of the session
#   TPO   Time Price Opp.    - how many 30-minute periods traded at each level
#
# DATA: the project's price table holds DAILY bars only, which cannot produce a
# real profile, so intraday bars are requested from yfinance (existing provider).
# Yahoo serves ~7 days of 1m and ~60 days of 5m/15m/30m bars. When they cannot
# be obtained the strategy returns ``dataAvailability.status = "unavailable"``
# and NO levels - nothing is estimated from daily candles.
#
# APPROXIMATION: bar data is not tick data. Each bar's volume is spread evenly
# over the price buckets between its low and high, so volume-at-price is an
# estimate whose precision improves with smaller intervals / tick sizes.
# ---------------------------------------------------------------------------

MARKET_PROFILE_NAME = "Market Profile"
MARKET_PROFILE_VERSION = "1.0.0"
MARKET_PROFILE_SOURCE = "Yahoo Finance via yfinance (intraday OHLCV, regular trading hours)"
MP_TPO_PERIOD_MIN = 30
MP_IB_MINUTES = 60
MP_REGULAR_SESSION_MIN = 390
MP_TARGET_BINS = 60
MP_MAX_BINS = 400
MP_NICE_TICKS = (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)
MP_INTERVAL_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30}
MP_FETCH_PERIOD = {"1m": "7d", "5m": "1mo", "15m": "1mo", "30m": "1mo"}
MP_SESSION_CLOSE_ET = datetime.time(16, 0)
MP_MAX_LATE_OPEN_MIN = 15
MP_THIN_SESSION_SHARE = 0.6
_TPO_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def _fetch_intraday(symbol: str, interval: str) -> pd.DataFrame | None:
    """Blocking intraday fetch (runs inside the router's worker thread). None when the
    provider fails or returns nothing; tests replace this function."""
    from app.scanners import yfinance_client

    try:
        return yfinance_client.fetch_intraday_history_blocking(
            symbol, interval, MP_FETCH_PERIOD[interval]
        )
    except Exception:  # noqa: BLE001 - provider errors must degrade to "unavailable"
        logger.warning("Intraday fetch failed for %s (%s)", symbol, interval, exc_info=True)
        return None


def _market_profile_cacheable(_params: MarketProfileParams | None) -> bool:
    # Intraday data changes minute by minute and a provider outage must not be cached
    # under the (daily) data-version key.
    return False


def _clean_intraday(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns={c: str(c).lower() for c in df.columns}).copy()
    for col in ("open", "high", "low", "close", "volume"):
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out[out.index.notna()]
    out = out[out["high"].notna() & out["low"].notna() & (out["low"] > 0) & (out["high"] >= out["low"])]
    out["close"] = out["close"].fillna((out["high"] + out["low"]) / 2)
    out["open"] = out["open"].fillna(out["close"])
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out[["open", "high", "low", "close", "volume"]]


def _auto_tick(low: float, high: float) -> float:
    target = max((high - low) / MP_TARGET_BINS, 0.0)
    for tick in MP_NICE_TICKS:
        if tick >= target:
            return tick
    return MP_NICE_TICKS[-1]


def _bin_range(low: float, high: float, base: float, tick: float, n_bins: int) -> tuple[int, int]:
    eps = 1e-9
    lo = int(np.floor((low - base) / tick + eps))
    hi = int(np.floor((high - base) / tick + eps))
    return max(lo, 0), min(hi, n_bins - 1)


def _value_area(weights: np.ndarray, pct: float) -> tuple[int, int, int]:
    """(poc_idx, val_idx, vah_idx). POC = heaviest bucket (ties -> nearest the middle of the
    range). The area grows from the POC by adding the heavier of the next two buckets above /
    below (tie -> above) until it holds ``pct`` % of the total weight."""
    n = len(weights)
    mid = (n - 1) / 2.0
    top = np.flatnonzero(weights == weights.max())
    poc = int(top[np.argmin(np.abs(top - mid))])
    target = weights.sum() * pct / 100.0
    lo = hi = poc
    acc = float(weights[poc])
    while acc < target and (lo > 0 or hi < n - 1):
        up_idx = [i for i in (hi + 1, hi + 2) if i < n]
        dn_idx = [i for i in (lo - 1, lo - 2) if i >= 0]
        up, dn = float(weights[up_idx].sum()), float(weights[dn_idx].sum())
        if up_idx and (not dn_idx or up >= dn):
            hi, acc = up_idx[-1], acc + up
        else:
            lo, acc = dn_idx[-1], acc + dn
    return poc, lo, hi


def _session_open_ts(day: pd.DataFrame) -> pd.Timestamp:
    return day.index[0]


def _profile_one_session(
    day: pd.DataFrame, interval_min: int, p: MarketProfileParams, tick_override: float | None
) -> dict:
    """Pure profile of ONE session's bars (index = bar start, tz-aware)."""
    s_low, s_high = float(day["low"].min()), float(day["high"].max())
    tick = tick_override or _auto_tick(s_low, s_high)
    base = np.floor(s_low / tick + 1e-9) * tick
    n_bins = int(np.floor((s_high - base) / tick + 1e-9)) + 1
    if n_bins > MP_MAX_BINS:
        raise Set3StrategyUnavailable(
            f"tick_size {tick:g} would create {n_bins} price buckets (max {MP_MAX_BINS}); use a larger tick_size."
        )
    start = _session_open_ts(day)
    volume = np.zeros(n_bins)
    for ts, row in day.iterrows():
        a, b = _bin_range(row["low"], row["high"], base, tick, n_bins)
        volume[a : b + 1] += row["volume"] / (b - a + 1)

    # TPO: one "letter" per 30-minute period, marking every bucket the period traded through
    minutes = ((day.index - start).total_seconds() // 60).astype(int)
    period_no = minutes // MP_TPO_PERIOD_MIN
    tpo = np.zeros(n_bins, dtype=int)
    letters: list[list[str]] = [[] for _ in range(n_bins)]
    for k in sorted(set(period_no.tolist())):
        grp = day[period_no == k]
        a, b = _bin_range(float(grp["low"].min()), float(grp["high"].max()), base, tick, n_bins)
        tpo[a : b + 1] += 1
        letter = _TPO_LETTERS[k % len(_TPO_LETTERS)]
        for i in range(a, b + 1):
            letters[i].append(letter)

    total_volume = float(volume.sum())
    basis = "volume" if total_volume > 0 else "tpo"
    weights = volume if basis == "volume" else tpo.astype(float)
    poc, val_i, vah_i = _value_area(weights, p.value_area_pct)
    va_actual = float(weights[val_i : vah_i + 1].sum() / weights.sum() * 100.0)

    ib_end = start + pd.Timedelta(minutes=MP_IB_MINUTES)
    ib = day[day.index < ib_end]
    last_bar_end = day.index[-1] + pd.Timedelta(minutes=interval_min)
    ib_complete = bool(last_bar_end >= ib_end and len(ib) > 0)
    price = lambda i: round(float(base + i * tick), 6)  # noqa: E731 - bucket lower edge
    return {
        "tick": tick, "base": base, "n_bins": n_bins, "volume": volume, "tpo": tpo,
        "letters": ["".join(x) for x in letters], "basis": basis, "poc": poc, "val": val_i,
        "vah": vah_i, "va_actual": va_actual, "total_volume": total_volume, "price": price,
        "ib": ib, "ib_complete": ib_complete, "ib_end": ib_end, "start": start,
        "end": last_bar_end, "high": s_high, "low": s_low,
        "open": float(day["open"].iloc[0]), "close": float(day["close"].iloc[-1]),
    }


def _market_profile_unavailable(
    ctx: Set3Context, p: MarketProfileParams, reason: str, *, sessions: list[str] | None = None,
    tz: str | None = None,
) -> dict:
    return to_jsonable(
        {
            "strategy_id": MARKET_PROFILE_ID,
            "name": MARKET_PROFILE_NAME,
            "subcategory": "Auction / Volume Profile",
            "symbol": ctx.symbol,
            "description": _MP_DESCRIPTION,
            "calculation_version": MARKET_PROFILE_VERSION,
            "calculation_status": "unavailable",
            "parameters": _mp_parameters(p),
            "data_availability": {
                "status": "unavailable", "reason": reason, "source": MARKET_PROFILE_SOURCE,
                "interval": p.interval, "timezone": tz, "bars_used": 0,
                "sessions_available": sessions or [],
            },
            "levels": None,
            "volume_profile": [],
            "tpo_profile": [],
            "recent_sessions": [],
            "assumptions": _MP_ASSUMPTIONS,
            "limitations": _MP_LIMITATIONS,
            "warnings": [reason],
            "notes": [],
        }
    )


_MP_DESCRIPTION = (
    "Describes where one trading session spent its volume and time: the Point of Control (most "
    "active price), the Value Area (about 70% of volume) with its high and low, the Initial "
    "Balance (first hour range), a volume-at-price distribution and a TPO (30-minute) profile."
)
_MP_ASSUMPTIONS = [
    "A session is one calendar trading day of regular-hours bars; the profile covers that day only.",
    "Each bar's volume is spread evenly across the price buckets between its low and high.",
    "TPO periods are 30 minutes from the first bar of the session (A = first 30 minutes).",
    "Initial Balance is the high/low of bars starting within the first 60 minutes.",
    "Price levels are the lower edge of each price bucket.",
]
_MP_LIMITATIONS = [
    "Built from intraday bars, not tick data; volume-at-price is an estimate.",
    "Yahoo only provides about 7 days of 1-minute and about 60 days of 5/15/30-minute bars.",
    "Daily bars cannot produce a Market Profile, so none is ever derived from them.",
    "Descriptive analytics of past trading, not a trading signal or investment advice.",
]


def _mp_parameters(p: MarketProfileParams) -> dict:
    return {
        "interval": p.interval,
        "session_date": p.session_date.isoformat() if p.session_date else None,
        "tick_size": p.tick_size,
        "tick_size_mode": "fixed" if p.tick_size else "auto",
        "value_area_pct": p.value_area_pct,
        "recent_sessions": p.recent_sessions,
        "tpo_period_minutes": MP_TPO_PERIOD_MIN,
        "initial_balance_minutes": MP_IB_MINUTES,
        "volume_distribution": "uniform across each bar's low-high range",
    }


def build_market_profile(
    ctx: Set3Context, bars: pd.DataFrame | None, now: datetime.datetime | None = None
) -> dict:
    """Pure Market Profile from already-fetched intraday bars (``None`` = provider gave nothing)."""
    p: MarketProfileParams = ctx.params or MarketProfileParams()
    if bars is None or len(bars) == 0:
        return _market_profile_unavailable(
            ctx, p,
            f"No intraday ({p.interval}) data is available for {ctx.symbol}: the provider returned "
            "nothing (outage, unsupported symbol or no recent trading). A Market Profile is not "
            "estimated from daily bars.",
        )
    df = _clean_intraday(bars)
    if df.empty:
        return _market_profile_unavailable(ctx, p, "The intraday data returned by the provider contained no valid bars.")
    tz = str(df.index.tz) if getattr(df.index, "tz", None) is not None else None
    interval_min = MP_INTERVAL_MINUTES[p.interval]
    sessions = sorted({ts.date() for ts in df.index})
    session_strs = [d.isoformat() for d in sessions]

    target = p.session_date or sessions[-1]
    if target not in sessions:
        return _market_profile_unavailable(
            ctx, p,
            f"No {p.interval} bars exist for session {target.isoformat()}; sessions available from the "
            f"provider: {session_strs[0]} to {session_strs[-1]}.",
            sessions=session_strs, tz=tz,
        )
    day = df[[ts.date() == target for ts in df.index]]
    try:
        prof = _profile_one_session(day, interval_min, p, p.tick_size)
    except Set3StrategyUnavailable as exc:
        return _market_profile_unavailable(ctx, p, str(exc), sessions=session_strs, tz=tz)

    now_et = now or _now_et()
    complete = bool(target < now_et.date() or (target == now_et.date() and now_et.time() >= MP_SESSION_CLOSE_ET))
    expected = max(MP_REGULAR_SESSION_MIN // interval_min, 1)
    warnings: list[str] = []
    status = "available"
    reason = None
    if not complete:
        warnings.append("The session is still in progress; levels will change as new bars arrive.")
        status = "partial"
    if prof["basis"] == "tpo":
        warnings.append("The provider reported no volume for this session; POC and Value Area are based on TPO counts.")
        status = "partial"
        reason = "No volume reported; TPO-based profile only."
    if complete and len(day) < expected * MP_THIN_SESSION_SHARE:
        warnings.append(
            f"Only {len(day)} of about {expected} expected {p.interval} bars are present "
            "(early close or missing data); the profile may be incomplete."
        )
        status = "partial" if status == "available" else status
    open_ts = prof["start"]
    if open_ts.time() > (datetime.datetime.combine(target, datetime.time(9, 30)) + datetime.timedelta(minutes=MP_MAX_LATE_OPEN_MIN)).time():
        warnings.append(f"The first bar starts at {open_ts.strftime('%H:%M')}; the opening range may be missing.")
        status = "partial" if status == "available" else status
    if not prof["ib_complete"]:
        warnings.append("The first hour of the session is not fully covered, so the Initial Balance is incomplete.")

    price, poc, val_i, vah_i = prof["price"], prof["poc"], prof["val"], prof["vah"]
    ib = prof["ib"]
    ib_block = None
    if len(ib):
        ib_hi, ib_lo = float(ib["high"].max()), float(ib["low"].min())
        last = prof["close"]
        ib_block = {
            "start": prof["start"].isoformat(), "end": prof["ib_end"].isoformat(),
            "high": ib_hi, "low": ib_lo, "range": ib_hi - ib_lo, "complete": prof["ib_complete"],
            "extension_above": max(prof["high"] - ib_hi, 0.0), "extension_below": max(ib_lo - prof["low"], 0.0),
            "last_close_vs_ib": "above" if last > ib_hi else "below" if last < ib_lo else "inside",
        }
    ib_lo_i = ib_hi_i = None
    if ib_block:
        ib_lo_i = int(np.floor((ib_block["low"] - prof["base"]) / prof["tick"] + 1e-9))
        ib_hi_i = int(np.floor((ib_block["high"] - prof["base"]) / prof["tick"] + 1e-9))
    total_vol = prof["total_volume"]
    n_bins = prof["n_bins"]
    volume_profile = [
        {
            "price": price(i), "volume": float(prof["volume"][i]),
            "volume_pct": float(prof["volume"][i] / total_vol * 100.0) if total_vol > 0 else 0.0,
            "in_value_area": val_i <= i <= vah_i, "is_poc": i == poc,
        }
        for i in range(n_bins - 1, -1, -1)  # highest price first (chart friendly)
    ] if total_vol > 0 else []
    tpo_profile = [
        {
            "price": price(i), "tpo_count": int(prof["tpo"][i]), "letters": prof["letters"][i],
            "in_value_area": val_i <= i <= vah_i, "is_poc": i == poc,
            "in_initial_balance": bool(ib_lo_i is not None and ib_lo_i <= i <= ib_hi_i),
        }
        for i in range(n_bins - 1, -1, -1)
    ]

    # compact summaries of the other recent sessions (own automatic tick size per session)
    recent: list[dict] = []
    others = [d for d in sessions if d != target][-p.recent_sessions:] if p.recent_sessions else []
    for d in reversed(others):
        sub = df[[ts.date() == d for ts in df.index]]
        try:
            sp = _profile_one_session(sub, interval_min, p, p.tick_size)
        except Set3StrategyUnavailable:
            recent.append({"session_date": d.isoformat()})
            continue
        sib = sp["ib"]
        recent.append(
            {
                "session_date": d.isoformat(), "poc": sp["price"](sp["poc"]), "vah": sp["price"](sp["vah"]),
                "val": sp["price"](sp["val"]), "session_high": sp["high"], "session_low": sp["low"],
                "ib_high": float(sib["high"].max()) if len(sib) else None,
                "ib_low": float(sib["low"].min()) if len(sib) else None,
                "total_volume": sp["total_volume"], "complete": d < now_et.date(),
            }
        )

    levels = {
        "poc": price(poc), "vah": price(vah_i), "val": price(val_i), "poc_basis": prof["basis"],
        "value_area_target_pct": p.value_area_pct, "value_area_actual_pct": prof["va_actual"],
        "session_open": prof["open"], "session_high": prof["high"], "session_low": prof["low"],
        "session_close": prof["close"], "total_volume": total_vol, "tick_size": prof["tick"],
        "price_bins": n_bins, "initial_balance": ib_block,
    }
    close = prof["close"]
    where = "inside" if price(val_i) <= close <= price(vah_i) + prof["tick"] else "above" if close > price(vah_i) else "below"
    summary = (
        f"Session {target.isoformat()}: POC {price(poc):.2f}, Value Area {price(val_i):.2f} - {price(vah_i):.2f} "
        f"({prof['va_actual']:.0f}% of {prof['basis']}); the last price {close:.2f} is {where} the Value Area."
    )
    return to_jsonable(
        {
            "strategy_id": MARKET_PROFILE_ID,
            "name": MARKET_PROFILE_NAME,
            "subcategory": "Auction / Volume Profile",
            "symbol": ctx.symbol,
            "description": _MP_DESCRIPTION,
            "calculation_version": MARKET_PROFILE_VERSION,
            "calculation_status": "ok" if status == "available" else "partial",
            "parameters": _mp_parameters(p),
            "data_availability": {
                "status": status, "reason": reason, "source": MARKET_PROFILE_SOURCE,
                "interval": p.interval, "timezone": tz, "bars_used": int(len(day)), "expected_bars": expected,
                "session_date": target.isoformat(), "session_start": prof["start"].isoformat(),
                "session_end": prof["end"].isoformat(), "session_complete": complete,
                "sessions_available": session_strs,
            },
            "levels": levels,
            "volume_profile": volume_profile,
            "tpo_profile": tpo_profile,
            "recent_sessions": recent,
            "interpretation": {
                "summary": summary,
                "points": [
                    "Prices inside the Value Area are where most of the session's activity occurred; "
                    "the POC is the single most accepted price.",
                    "The Initial Balance is the first hour's range; trading beyond it is an extension.",
                ],
                "classification": f"price_{where}_value_area",
            },
            "assumptions": _MP_ASSUMPTIONS,
            "limitations": _MP_LIMITATIONS,
            "warnings": warnings,
            "notes": [
                "volume_profile and tpo_profile are ordered from the highest to the lowest price.",
                "VAH / VAL are the highest / lowest price buckets inside the Value Area.",
            ],
        }
    )


def compute_market_profile(ctx: Set3Context) -> dict:
    p: MarketProfileParams = ctx.params or MarketProfileParams()
    return build_market_profile(ctx, _fetch_intraday(ctx.symbol, p.interval))


# ---------------------------------------------------------------------------
# Registry - add new technical strategies here
# ---------------------------------------------------------------------------

TECHNICAL_STRATEGIES: dict[str, Set3Strategy] = {
    RSI_MACD_ID: Set3Strategy(
        key=RSI_MACD_ID,
        title=RSI_MACD_NAME,
        category="technical",
        compute=compute_rsi_macd_strategy,
    ),
    MA_CROSS_ID: Set3Strategy(
        key=MA_CROSS_ID,
        title=MA_CROSS_NAME,
        category="technical",
        compute=compute_moving_average_cross,
        cacheable=_ma_cross_cacheable,
    ),
    MARKET_PROFILE_ID: Set3Strategy(
        key=MARKET_PROFILE_ID,
        title=MARKET_PROFILE_NAME,
        category="technical",
        compute=compute_market_profile,
        cacheable=_market_profile_cacheable,
    ),
}
