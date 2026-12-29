"""
M2 Liquidity - Market Growth Divergence (Quantitative -> Macro / Liquidity).

    Growth Divergence = M2 money-supply growth - S&P 500 growth      (percentage points)

Both growth rates use the SAME window (``growth_period_months``) on MONTH-END observations:

* M2: FRED ``M2SL`` (seasonally adjusted, default) or ``M2NS``; one monthly value per
  month, read from the public FRED CSV download (no API key).
* S&P 500: the ``^GSPC`` index close via the existing yfinance wrapper, last close of each
  month. The benchmark is ALWAYS the S&P 500, whichever ETF the request is for; the selected
  ETF's own growth is reported separately in ``etf_context``.

Months are aligned on the calendar month; a month still in progress is dropped so a partial
month is never compared with a complete one. M2 is published with a lag, so the newest
common month is limited by M2 (``data_availability.endDate`` says which).
"""

from __future__ import annotations

import datetime
import io
import logging
import math

import httpx
import numpy as np
import pandas as pd

from app.scanners import yfinance_client
from app.strategies.set_3_strategies.base import StrategyDescriptor
from app.strategies.set_3_strategies.schemas.quantitative import (
    MONEY_FLOW_DIVERGENCE_ID,
    DataAvailability,
    MfdCurrent,
    MfdEpisode,
    MfdEtfContext,
    MfdPoint,
    MfdSummary,
    MoneyFlowDivergenceParams,
    MoneyFlowDivergenceResult,
)

logger = logging.getLogger(__name__)

CALCULATION_VERSION = "mfd-1.0.0"
NAME = "M2 Liquidity-Market Growth Divergence"
DESCRIPTOR = StrategyDescriptor(
    strategy_id=MONEY_FLOW_DIVERGENCE_ID,
    name=NAME,
    category="quantitative",
    subcategory="Macro / Liquidity",
    description="M2 money-supply growth minus S&P 500 growth.",
    calculation_version=CALCULATION_VERSION,
)
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_SOURCE = "FRED (Federal Reserve Bank of St. Louis), series {series}"
SP500_SYMBOL = "^GSPC"
SP500_SOURCE = "Yahoo Finance via yfinance, ^GSPC (S&P 500 index), month-end close"
HTTP_TIMEOUT_SECONDS = 30.0

ASSUMPTIONS = [
    "Growth = percentage change of the month-end level over `growthPeriodMonths` months.",
    "The benchmark is the S&P 500 index (^GSPC) for every ETF; it is never replaced by the selected ETF.",
    "A month still in progress is excluded; only months present in BOTH series are compared.",
    "Signal: divergence above +threshold = liquidity_exceeds_market, below -threshold = "
    "market_exceeds_liquidity, otherwise balanced.",
]
LIMITATIONS = [
    "M2 is published with a lag and is revised; the newest months can change.",
    "The S&P 500 index excludes dividends (price return); M2 growth is a nominal level change.",
    "Liquidity growth exceeding market growth describes the past; it does not forecast returns.",
]


class MfdDataError(Exception):
    """A required source could not be read (message is client-safe)."""


def _month_period(index: pd.DatetimeIndex) -> pd.PeriodIndex:
    return pd.DatetimeIndex(index).to_period("M")


def parse_m2_csv(text: str, series: str) -> pd.Series:
    """FRED CSV -> month-indexed float series (PeriodIndex 'M'); missing values ('.') dropped."""
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] < 2 or series not in df.columns:
        raise MfdDataError(f"FRED returned an unexpected format for {series}.")
    values = pd.to_numeric(df[series], errors="coerce")
    idx = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    s = pd.Series(values.to_numpy(), index=idx).dropna()
    s = s[s.index.notna() & (s > 0)]
    if s.empty:
        raise MfdDataError(f"FRED returned no usable observations for {series}.")
    s.index = _month_period(s.index)
    return s[~s.index.duplicated(keep="last")].sort_index()


def month_end_levels(daily_close: pd.Series, today: datetime.date) -> pd.Series:
    """Last close of each COMPLETED calendar month (the month containing ``today`` is dropped)."""
    s = pd.to_numeric(daily_close, errors="coerce").dropna()
    s = s[s > 0]
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx
    monthly = s.groupby(_month_period(s.index)).last()
    current = pd.Period(today, freq="M")
    return monthly[monthly.index < current]


def compute_divergence(m2: pd.Series, sp: pd.Series, params: MoneyFlowDivergenceParams) -> pd.DataFrame:
    """Aligned monthly frame with growth rates, divergence and signal."""
    n = params.growth_period_months
    df = pd.concat({"m2": m2, "sp": sp}, axis=1).dropna()
    df["m2_g"] = (df["m2"] / df["m2"].shift(n) - 1.0) * 100.0
    df["sp_g"] = (df["sp"] / df["sp"].shift(n) - 1.0) * 100.0
    df["div"] = df["m2_g"] - df["sp_g"]
    thr = params.divergence_threshold_pct
    df["signal"] = np.where(
        df["div"].isna(), None,
        np.where(df["div"] > thr, "liquidity_exceeds_market",
                 np.where(df["div"] < -thr, "market_exceeds_liquidity", "balanced")),
    )
    return df


def _r(v, d=4):
    if v is None:
        return None
    f = float(v)
    return round(f, d) if math.isfinite(f) else None


def _iso(period) -> str:
    return period.to_timestamp(how="end").date().isoformat()


def _episodes(df: pd.DataFrame) -> list[MfdEpisode]:
    out: list[MfdEpisode] = []
    flag = (df["div"] > 0).fillna(False).to_numpy()
    idx = df.index
    i = 0
    while i < len(flag):
        if flag[i]:
            j = i
            while j + 1 < len(flag) and flag[j + 1]:
                j += 1
            seg = df["div"].iloc[i : j + 1]
            out.append(MfdEpisode(
                start=_iso(idx[i]), end=_iso(idx[j]), months=j - i + 1,
                peak_divergence_pct=_r(seg.max(), 2), ongoing=(j == len(flag) - 1),
            ))
            i = j + 1
        else:
            i += 1
    return out


def build_result(
    symbol: str,
    params: MoneyFlowDivergenceParams,
    m2: pd.Series,
    sp: pd.Series,
    etf_monthly: pd.Series | None,
    *,
    today: datetime.date,
) -> MoneyFlowDivergenceResult:
    """Pure calculation from already-fetched monthly series."""
    df = compute_divergence(m2, sp, params)
    cutoff = pd.Period(today, freq="M") - params.lookback_years * 12
    df = df[df.index >= cutoff]
    valid = df.dropna(subset=["div"])
    base = dict(
        symbol=symbol, calculation_version=CALCULATION_VERSION, parameters=params,
        data_sources={"m2": FRED_SOURCE.format(series=params.m2_series), "sp500": SP500_SOURCE},
        assumptions=ASSUMPTIONS, limitations=LIMITATIONS,
    )
    if valid.empty:
        return MoneyFlowDivergenceResult(
            calculation_status="unavailable",
            data_availability=DataAvailability(
                status="unavailable",
                message=(
                    f"Fewer than {params.growth_period_months + 1} overlapping monthly M2 / S&P 500 "
                    "observations are available for the requested lookback."
                ),
                observations=int(len(df)),
            ),
            warnings=["Not enough overlapping history to compute a growth divergence."], **base,
        )

    def pt(period, r) -> MfdPoint:
        return MfdPoint(
            date=_iso(period), m2_level=_r(r["m2"], 2), sp500_level=_r(r["sp"], 2),
            m2_growth_pct=_r(r["m2_g"], 3), sp500_growth_pct=_r(r["sp_g"], 3),
            divergence_pct=_r(r["div"], 3), signal=r["signal"], liquidity_exceeds_market=bool(r["div"] > 0),
        )

    history = [pt(p, r) for p, r in valid.iloc[-params.max_history_points:].iterrows()]
    last_p, last = valid.index[-1], valid.iloc[-1]
    divs = valid["div"].to_numpy()
    pctl = float((divs <= last["div"]).mean() * 100.0)
    sd = float(divs.std(ddof=1)) if len(divs) > 2 else float("nan")
    z = (float(last["div"]) - float(divs.mean())) / sd if math.isfinite(sd) and sd > 0 else None
    sign = divs > 0
    run = 1
    while run < len(sign) and sign[-1 - run] == sign[-1]:
        run += 1
    current = MfdCurrent(
        date=_iso(last_p), m2_growth_pct=_r(last["m2_g"], 3), sp500_growth_pct=_r(last["sp_g"], 3),
        divergence_pct=_r(last["div"], 3), signal=last["signal"], liquidity_exceeds_market=bool(last["div"] > 0),
        divergence_percentile=_r(pctl, 1), divergence_zscore=_r(z, 3), months_in_current_regime=run,
    )
    counts = valid["signal"].value_counts().to_dict()
    summary = MfdSummary(
        observations=int(len(valid)), first_date=history[0].date, last_date=current.date,
        mean_divergence_pct=_r(divs.mean(), 3), median_divergence_pct=_r(np.median(divs), 3),
        max_divergence_pct=_r(divs.max(), 3), min_divergence_pct=_r(divs.min(), 3),
        months_liquidity_exceeds_market=int(sign.sum()),
        share_liquidity_exceeds_market_pct=_r(sign.mean() * 100.0, 1),
        signal_counts={str(k): int(v) for k, v in counts.items()},
    )

    etf_ctx = None
    if etf_monthly is not None and len(etf_monthly) > params.growth_period_months:
        g = ((etf_monthly / etf_monthly.shift(params.growth_period_months) - 1.0) * 100.0).dropna()
        if len(g):
            e_last = float(g.iloc[-1])
            aligned = g.index[-1] == last_p
            etf_ctx = MfdEtfContext(
                symbol=symbol, etf_growth_pct=_r(e_last, 3), as_of=_iso(g.index[-1]),
                etf_minus_sp500_pct=_r(e_last - float(last["sp_g"]), 3) if aligned else None,
                m2_minus_etf_pct=_r(float(last["m2_g"]) - e_last, 3) if aligned else None,
                note=(
                    "The selected ETF's growth (adjusted close) over the same window, shown for context only. "
                    "The divergence and its signal always use the S&P 500 benchmark."
                ),
            )

    warnings: list[str] = []
    if len(valid) < 24:
        warnings.append("Fewer than 24 monthly observations; percentile and z-score are weak.")
    if (pd.Period(today, freq="M") - last_p).n > 2:
        warnings.append("The newest overlapping month is more than two months old (M2 publication lag or provider gap).")
    return MoneyFlowDivergenceResult(
        calculation_status="ok",
        data_availability=DataAvailability(
            status="available", observations=int(len(valid)), start_date=history[0].date, end_date=current.date,
            components={"m2": "available", "sp500": "available",
                        "selected_etf": "available" if etf_ctx else "unavailable"},
        ),
        current=current, summary=summary, history=history, episodes=_episodes(valid), etf_context=etf_ctx,
        warnings=warnings, **base,
    )


def unavailable_result(
    symbol: str, params: MoneyFlowDivergenceParams, message: str, *, status: str = "unavailable"
) -> MoneyFlowDivergenceResult:
    return MoneyFlowDivergenceResult(
        symbol=symbol, calculation_status=status, calculation_version=CALCULATION_VERSION,
        parameters=params, assumptions=ASSUMPTIONS, limitations=LIMITATIONS, warnings=[message],
        data_sources={"m2": FRED_SOURCE.format(series=params.m2_series), "sp500": SP500_SOURCE},
        data_availability=DataAvailability(status="unavailable", message=message),
    )


async def fetch_m2(series: str, start: datetime.date) -> pd.Series:
    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS, follow_redirects=True) as client:
            r = await client.get(FRED_CSV_URL, params={"id": series, "cosd": start.isoformat()})
        r.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        logger.warning("FRED %s download failed: %s", series, exc)
        raise MfdDataError(f"M2 data ({series}) could not be retrieved from FRED.") from exc
    return parse_m2_csv(r.text, series)


async def fetch_sp500(start: datetime.date, end: datetime.date) -> pd.Series:
    df = await yfinance_client.fetch_price_history_range(SP500_SYMBOL, start, end)
    if df is None or "Close" not in getattr(df, "columns", []):
        raise MfdDataError("S&P 500 (^GSPC) history could not be retrieved from the data provider.")
    return df["Close"]


async def run_money_flow_divergence(
    symbol: str, params: MoneyFlowDivergenceParams, etf_prices: pd.Series | None = None,
    *, today: datetime.date | None = None,
) -> MoneyFlowDivergenceResult:
    today = today or datetime.datetime.now(datetime.timezone.utc).date()
    # extra history so the first growth value of the lookback window exists
    start = today - datetime.timedelta(days=int((params.lookback_years + 1) * 366) + params.growth_period_months * 31)
    try:
        m2 = await fetch_m2(params.m2_series, start)
        sp_daily = await fetch_sp500(start, today)
    except MfdDataError as exc:
        return unavailable_result(symbol, params, str(exc))
    sp = month_end_levels(sp_daily, today)
    etf_monthly = month_end_levels(etf_prices, today) if etf_prices is not None and len(etf_prices) else None
    return build_result(symbol, params, m2, sp, etf_monthly, today=today)
