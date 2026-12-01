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

import numpy as np
import pandas as pd

from app.schemas.strategy_set3 import RsiMacdParams
from app.strategies.set_3_strategies.common import (
    Set3Context,
    Set3Strategy,
    Set3StrategyUnavailable,
    rnd,
    to_jsonable,
)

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
# Registry - add new technical strategies here
# ---------------------------------------------------------------------------

TECHNICAL_STRATEGIES: dict[str, Set3Strategy] = {
    RSI_MACD_ID: Set3Strategy(
        key=RSI_MACD_ID,
        title=RSI_MACD_NAME,
        category="technical",
        compute=compute_rsi_macd_strategy,
    ),
}
