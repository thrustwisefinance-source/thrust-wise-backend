"""
Single-stock details: extraction (yfinance payloads -> stored `details_json`)
and assembly (stored data -> GET /api/scanners/stocks/{symbol} response).

PURE module: no database access, no provider calls, no clock reads except
where `now` is passed in. Ingestion (app.scanners.data) calls
`extract_stock_details`; the service (app.scanners.stock_details_service)
loads rows and calls `build_stock_details`.

Where each section comes from
-----------------------------
* companyProfile, valuationMetrics, financialInformation, profitability,
  balanceSheet, dividends  -> `details_json` on the EXISTING
  StockFundamentalsSnapshot row (written by the existing fundamentals
  ingestion, from the SAME yfinance fetch - see app.scanners.data).
* ownership, shares outstanding / float, ROE, institutional holders count
  -> the snapshot's EXISTING typed columns (no duplication).
* marketData price/volume/52-week -> `daily_prices` (PostgreSQL) when stored;
  beta and market cap (no daily_prices equivalent) from the snapshot.
  The provider's own snapshot values are only a labelled fallback.
* Legacy rows written before migration 0006 have no `details_json`; they
  still contribute everything their old columns / `valuation_inputs_json`
  held, and the rest is reported as missing (never invented).

Nothing here fabricates data: a value the provider did not give is None, and
`dataAvailability` lists it as missing.
"""

from __future__ import annotations

import datetime
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

import pandas as pd
from pydantic.alias_generators import to_camel

from app.schemas.stock_details import (
    AnnualEarningsPoint,
    BalanceSheet,
    CompanyProfile,
    DataAvailability,
    DataFreshness,
    DividendInformation,
    DividendPoint,
    FinancialInformation,
    MarketData,
    OwnershipInformation,
    Profitability,
    QuarterlyEarningsPoint,
    SectionAvailability,
    StockDetailsResponse,
    ValuationMetrics,
)

PROVIDER = "Yahoo Finance via yfinance"
DETAILS_SCHEMA_VERSION = 1

QUARTERLY_HISTORY_LIMIT = 12
ANNUAL_HISTORY_LIMIT = 5
DIVIDEND_HISTORY_LIMIT = 20
AVERAGE_VOLUME_WINDOW = 63  # ~3 trading months, same window Yahoo's averageVolume uses
FIFTY_TWO_WEEK_DAYS = 365
FIFTY_TWO_WEEK_MIN_COVERAGE_DAYS = 360  # stored history must span ~a year to trust a DB 52w range
PRICE_STALE_AFTER_DAYS = 7

# ---------------------------------------------------------------------------
# Small value helpers
# ---------------------------------------------------------------------------


def num(value: Any) -> float | None:
    """float(value) if a real finite number, else None (NaN/inf/None/bool/junk -> None)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def classify_raw(value: Any) -> str:
    """How a RAW provider value should be described: 'ok' | 'missing' | 'invalid'.

    missing  - absent / None / NaN / empty / 'N/A': the provider has no value.
    invalid  - a value is present but is not a usable finite number
               (e.g. Yahoo's string 'Infinity', +/-inf, or other junk).
    """
    if value is None:
        return "missing"
    if isinstance(value, bool):
        return "invalid"
    if isinstance(value, str):
        text = value.strip()
        if text == "" or text.upper() in {"N/A", "NA", "NAN", "NONE", "NULL", "-"}:
            return "missing"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return "invalid"
    if math.isnan(f):
        return "missing"
    return "ok" if math.isfinite(f) else "invalid"


def _first_num(info: dict, *keys: str) -> float | None:
    for key in keys:
        value = num(info.get(key))
        if value is not None:
            return value
    return None


def _text(value: Any, max_len: int | None = None) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    return cleaned[:max_len] if max_len else cleaned


def _epoch_to_iso_date(value: Any) -> str | None:
    n = num(value)
    if n is None or n <= 0:
        return None
    try:
        return datetime.datetime.fromtimestamp(n, tz=datetime.timezone.utc).date().isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _iso_date(value: Any) -> str | None:
    if hasattr(value, "date"):
        try:
            return value.date().isoformat()
        except Exception:  # noqa: BLE001
            return None
    if isinstance(value, str) and len(value) >= 10:
        return value[:10]
    return None


def _latest_statement_value(
    df: pd.DataFrame | None, labels: tuple[str, ...]
) -> tuple[float | None, str | None, str | None]:
    """(value, period, label) from the most recent column that has a real value
    for any of `labels`. Each metric is read from ONE column (never mixed)."""
    if df is None or getattr(df, "empty", True):
        return None, None, None
    for column in sorted(df.columns, key=lambda c: str(c), reverse=True):
        for label in labels:
            if label in df.index:
                value = num(df.at[label, column])
                if value is not None:
                    return value, _iso_date(column), label
    return None, None, None


def derive_business_summary(description: str | None, max_sentences: int = 2, max_chars: int = 400) -> str | None:
    """First sentences of the provider description (clearly derived, see schema)."""
    if not description:
        return None
    sentences = re.split(r"(?<=[.!?])\s+", description.strip())
    excerpt = " ".join(sentences[:max_sentences]).strip()
    if len(excerpt) > max_chars:
        excerpt = excerpt[: max_chars - 1].rstrip() + "…"
    return excerpt or None


# ---------------------------------------------------------------------------
# Extraction (ingestion side)
# ---------------------------------------------------------------------------


def _quarterly_earnings(earnings_dates_df: pd.DataFrame | None) -> list[dict]:
    if earnings_dates_df is None or "Reported EPS" not in earnings_dates_df.columns:
        return []
    rows = []
    for index, row in earnings_dates_df.iterrows():
        actual = num(row.get("Reported EPS"))
        if actual is None:  # upcoming / not yet reported - never shown as 0
            continue
        date = _iso_date(index)
        if date is None:
            continue
        rows.append(
            {
                "period": date,
                "eps_actual": actual,
                "eps_estimate": num(row.get("EPS Estimate")),
                "surprise_percent": num(row.get("Surprise(%)")),
            }
        )
    rows.sort(key=lambda r: r["period"], reverse=True)
    return rows[:QUARTERLY_HISTORY_LIMIT]


def _annual_earnings(income_df: pd.DataFrame | None) -> list[dict]:
    if income_df is None or getattr(income_df, "empty", True):
        return []
    eps_label = next((l for l in ("Diluted EPS", "Basic EPS") if l in income_df.index), None)
    out = []
    for column in income_df.columns:
        period = _iso_date(column) or str(column)[:10]
        try:
            year = int(period[:4])
        except ValueError:
            continue

        def cell(label: str | None) -> float | None:
            return num(income_df.at[label, column]) if label and label in income_df.index else None

        eps = cell(eps_label)
        revenue = cell("Total Revenue")
        net_income = cell("Net Income")
        if eps is None and revenue is None and net_income is None:
            continue
        out.append(
            {"period": period, "fiscal_year": year, "eps": eps, "revenue": revenue, "net_income": net_income}
        )
    out.sort(key=lambda r: r["period"])
    return out[-ANNUAL_HISTORY_LIMIT:]


def _dividend_history(series: pd.Series | None) -> list[dict]:
    if series is None or len(series) == 0:
        return []
    rows = []
    for index, value in series.items():
        amount = num(value)
        date = _iso_date(index)
        if amount is None or amount <= 0 or date is None:
            continue
        rows.append({"ex_date": date, "amount": amount})
    rows.sort(key=lambda r: r["ex_date"])
    return rows[-DIVIDEND_HISTORY_LIMIT:]


def info_has_substance(info: dict | None) -> bool:
    """Yahoo returns a near-empty dict (e.g. only trailingPegRatio) for invalid /
    delisted tickers; that must be treated as 'no data', not as a company."""
    if not info:
        return False
    return any(
        info.get(k) not in (None, "", {})
        for k in ("longName", "shortName", "currentPrice", "regularMarketPrice", "marketCap", "sector", "quoteType")
    )


def extract_stock_details(
    info: dict | None,
    income_df: pd.DataFrame | None,
    balance_df: pd.DataFrame | None,
    earnings_dates_df: pd.DataFrame | None,
    dividends: pd.Series | None,
    *,
    extracted_at: datetime.datetime | None = None,
) -> dict:
    """Build the `details_json` payload from payloads ingestion ALREADY fetched.

    Every value passes through `num()` so the result is JSON-safe (no NaN/inf)
    and a missing provider field is None. Nothing is defaulted.
    """
    info = info or {}
    now = extracted_at or datetime.datetime.now(datetime.timezone.utc)

    price = _first_num(info, "currentPrice", "regularMarketPrice")
    prev_close = _first_num(info, "previousClose", "regularMarketPreviousClose")
    description = _text(info.get("longBusinessSummary"))

    operating_income, operating_income_period, operating_income_label = _latest_statement_value(
        income_df, ("Operating Income", "EBIT")
    )
    total_assets, assets_period, _ = _latest_statement_value(balance_df, ("Total Assets",))
    total_liabilities, liabilities_period, _ = _latest_statement_value(
        balance_df, ("Total Liabilities Net Minority Interest", "Total Liabilities")
    )

    forward_peg = num(info.get("pegRatio"))
    trailing_peg = num(info.get("trailingPegRatio"))
    if forward_peg is not None:
        peg, peg_basis = forward_peg, "forward"
    elif trailing_peg is not None:
        peg, peg_basis = trailing_peg, "trailing"
    else:
        peg, peg_basis = None, None

    history = _dividend_history(dividends)
    dividend_rate = num(info.get("dividendRate"))
    if dividend_rate is None:
        dividend_rate = num(info.get("trailingAnnualDividendRate"))
    # Yahoo's `dividendYield` changed units (fraction -> percent) in 2025, so it
    # is NOT used directly. The yield is DERIVED as annual rate / price, falling
    # back to Yahoo's trailing yield (always a fraction).
    reference_price = price if price and price > 0 else (prev_close if prev_close and prev_close > 0 else None)
    if dividend_rate is not None and dividend_rate > 0 and reference_price:
        dividend_yield, yield_basis = dividend_rate / reference_price, "annual dividend rate / price at ingestion"
    else:
        trailing_yield = num(info.get("trailingAnnualDividendYield"))
        dividend_yield = trailing_yield if trailing_yield and trailing_yield > 0 else None
        yield_basis = "trailing annual dividend yield (provider)" if dividend_yield else None

    return {
        "schema_version": DETAILS_SCHEMA_VERSION,
        "source": PROVIDER,
        "extracted_at": now.isoformat(),
        "profile": {
            "long_name": _text(info.get("longName")) or _text(info.get("shortName")),
            "country": _text(info.get("country")),
            "website": _text(info.get("website")),
            "description": description,
            "exchange_name": _text(info.get("fullExchangeName")) or _text(info.get("exchange")),
            "currency": _text(info.get("currency")),
            "quote_type": _text(info.get("quoteType")),
        },
        "market": {
            "current_price": price,
            "previous_close": prev_close,
            "volume": _first_num(info, "volume", "regularMarketVolume"),
            "average_volume": _first_num(info, "averageVolume", "averageDailyVolume3Month"),
            "fifty_two_week_high": num(info.get("fiftyTwoWeekHigh")),
            "fifty_two_week_low": num(info.get("fiftyTwoWeekLow")),
            "beta": num(info.get("beta")),
            "market_cap": num(info.get("marketCap")),
        },
        "valuation": {
            "trailing_pe": num(info.get("trailingPE")),
            "forward_pe": num(info.get("forwardPE")),
            "price_to_book": num(info.get("priceToBook")),
            "price_to_sales": num(info.get("priceToSalesTrailing12Months")),
            "enterprise_value": num(info.get("enterpriseValue")),
            "enterprise_value_to_ebitda": num(info.get("enterpriseToEbitda")),
            "peg_ratio": peg,
            "peg_ratio_basis": peg_basis,
        },
        "financials": {
            "financial_currency": _text(info.get("financialCurrency")),
            "revenue": num(info.get("totalRevenue")),
            "revenue_growth": num(info.get("revenueGrowth")),
            "gross_profit": num(info.get("grossProfits")),
            "operating_income": operating_income,
            "operating_income_period": operating_income_period,
            "operating_income_label": operating_income_label,
            "net_income": num(info.get("netIncomeToCommon")),
            "eps_trailing": num(info.get("trailingEps")),
            "earnings_growth": _first_num(info, "earningsGrowth", "earningsQuarterlyGrowth"),
        },
        "profitability": {
            "return_on_equity": num(info.get("returnOnEquity")),
            "return_on_assets": num(info.get("returnOnAssets")),
            "gross_margins": num(info.get("grossMargins")),
            "operating_margins": num(info.get("operatingMargins")),
            "profit_margins": num(info.get("profitMargins")),
        },
        "balance_sheet": {
            "total_assets": total_assets,
            "total_liabilities": total_liabilities,
            "period": assets_period or liabilities_period,
            "total_debt": num(info.get("totalDebt")),
            "total_cash": num(info.get("totalCash")),
            "current_ratio": num(info.get("currentRatio")),
            "quick_ratio": num(info.get("quickRatio")),
        },
        "dividends": {
            "yield": dividend_yield,
            "yield_basis": yield_basis,
            "rate": dividend_rate if dividend_rate and dividend_rate > 0 else None,
            "payout_ratio": num(info.get("payoutRatio")),
            "ex_dividend_date": _epoch_to_iso_date(info.get("exDividendDate")),
            "last_value": num(info.get("lastDividendValue")),
            "last_date": _epoch_to_iso_date(info.get("lastDividendDate")),
            "history": history,
        },
        "quarterly_earnings": _quarterly_earnings(earnings_dates_df),
        "annual_earnings": _annual_earnings(income_df),
        # How the RAW provider values behind the typed scanner columns looked,
        # so the Set 3 scanner can tell "missing" from "invalid" when it later
        # reads them back from PostgreSQL (see stock_data_service).
        "field_issues": {
            "forward_pe": classify_raw(info.get("forwardPE")),
            "debt_to_equity": classify_raw(info.get("debtToEquity")),
        },
    }


def extract_typed_scanner_columns(info: dict | None) -> dict:
    """Values for the typed StockFundamentalsSnapshot columns added in 0006."""
    info = info or {}
    return {
        "forward_pe": num(info.get("forwardPE")),
        "trailing_pe": num(info.get("trailingPE")),
        "debt_to_equity_provider_value": num(info.get("debtToEquity")),
    }


def parse_details_json(raw: str | None) -> dict | None:
    if not raw:
        return None
    try:
        loaded = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


# ---------------------------------------------------------------------------
# Price statistics from daily_prices (assembly side)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PriceStats:
    price_date: datetime.date
    current_price: float | None
    previous_close: float | None
    volume: int | None
    average_volume: float | None
    average_volume_window_days: int | None
    high_52w: float | None
    low_52w: float | None
    window_coverage_days: int
    observations: int


def compute_price_stats(rows: Iterable[tuple]) -> PriceStats | None:
    """rows: (date, high, low, close, volume), ascending by date. Returns None if empty.

    52-week range uses the stored intraday high/low (ignoring non-positive
    placeholder values) over the trailing 365 days, falling back to closes.
    """
    data = [r for r in rows if r[0] is not None and r[3] is not None and r[3] > 0]
    if not data:
        return None
    data.sort(key=lambda r: r[0])
    last = data[-1]
    last_date = last[0]
    cutoff = last_date - datetime.timedelta(days=FIFTY_TWO_WEEK_DAYS)
    window = [r for r in data if r[0] >= cutoff]

    highs = [r[1] for r in window if r[1] is not None and r[1] > 0] or [r[3] for r in window]
    lows = [r[2] for r in window if r[2] is not None and r[2] > 0] or [r[3] for r in window]

    vols = [int(r[4]) for r in data[-AVERAGE_VOLUME_WINDOW:] if r[4] is not None and r[4] > 0]
    last_volume = int(last[4]) if last[4] is not None and last[4] > 0 else None

    return PriceStats(
        price_date=last_date,
        current_price=float(last[3]),
        previous_close=float(data[-2][3]) if len(data) >= 2 else None,
        volume=last_volume,
        average_volume=(sum(vols) / len(vols)) if vols else None,
        average_volume_window_days=len(vols) if vols else None,
        high_52w=float(max(highs)) if highs else None,
        low_52w=float(min(lows)) if lows else None,
        window_coverage_days=(last_date - window[0][0]).days if window else 0,
        observations=len(data),
    )


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def _as_utc(dt: datetime.datetime | None) -> datetime.datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=datetime.timezone.utc)


def snapshot_age_hours(snapshot: Any, now: datetime.datetime) -> float | None:
    fetched = _as_utc(getattr(snapshot, "fetched_at", None)) if snapshot is not None else None
    if fetched is None:
        return None
    return (now - fetched).total_seconds() / 3600.0


def _availability(
    model: Any,
    fields: list[str],
    *,
    source: str | None,
    note: str | None = None,
) -> SectionAvailability:
    missing = []
    for name in fields:
        value = getattr(model, name)
        if value is None or (isinstance(value, list) and not value):
            missing.append(to_camel(name))  # same camelCase keys the client sees in the section
    total = len(fields)
    available = total - len(missing)
    status = "complete" if not missing else ("unavailable" if available == 0 else "partial")
    return SectionAvailability(
        status=status,
        available_fields=available,
        total_fields=total,
        missing_fields=missing,
        source=source,
        note=note,
    )


def _legacy_valuation_inputs(snapshot: Any) -> dict:
    raw = getattr(snapshot, "valuation_inputs_json", None) if snapshot is not None else None
    parsed = parse_details_json(raw)
    return parsed or {}


def build_stock_details(
    *,
    symbol: str,
    universe: str | None,
    member: Any | None,
    snapshot: Any | None,
    price_stats: PriceStats | None,
    now: datetime.datetime,
    ttl_hours: int,
    refresh_status: str,
) -> StockDetailsResponse:
    details = parse_details_json(getattr(snapshot, "details_json", None)) if snapshot is not None else None
    d = details or {}
    profile_d, market_d = d.get("profile") or {}, d.get("market") or {}
    val_d, fin_d = d.get("valuation") or {}, d.get("financials") or {}
    prof_d, bal_d, div_d = d.get("profitability") or {}, d.get("balance_sheet") or {}, d.get("dividends") or {}
    legacy = _legacy_valuation_inputs(snapshot)  # reuse already-stored valuation inputs
    notes: list[str] = []

    snap = lambda attr: getattr(snapshot, attr, None) if snapshot is not None else None  # noqa: E731

    # ---- A. company profile ------------------------------------------------
    description = profile_d.get("description")
    company_profile = CompanyProfile(
        symbol=symbol,
        company_name=profile_d.get("long_name") or snap("company_name") or getattr(member, "name", None),
        sector=snap("sector") or getattr(member, "sector", None),
        industry=snap("industry") or getattr(member, "industry", None),
        exchange=profile_d.get("exchange_name") or getattr(member, "exchange", None),
        country=profile_d.get("country"),
        website=profile_d.get("website"),
        description=description,
        business_summary=derive_business_summary(description),
    )

    # ---- B. market data (PostgreSQL daily_prices first) ----------------------
    use_db_price = price_stats is not None
    use_db_52w = (
        price_stats is not None
        and price_stats.window_coverage_days >= FIFTY_TWO_WEEK_MIN_COVERAGE_DAYS
        and price_stats.high_52w is not None
    )
    provider_52w_ok = market_d.get("fifty_two_week_high") is not None and market_d.get("fifty_two_week_low") is not None
    if price_stats is not None and not use_db_52w and not provider_52w_ok:
        use_db_52w = price_stats.high_52w is not None
        if use_db_52w:
            notes.append(
                f"52-week range computed from only {price_stats.window_coverage_days} days of stored price history."
            )

    if use_db_price:
        price_source = "database_daily_prices"
        current_price, previous_close = price_stats.current_price, price_stats.previous_close
        volume = price_stats.volume
        avg_volume, avg_window = price_stats.average_volume, price_stats.average_volume_window_days
        price_date = price_stats.price_date.isoformat()
    else:
        has_provider_price = market_d.get("current_price") is not None
        price_source = "provider_snapshot" if has_provider_price else None
        current_price, previous_close = market_d.get("current_price"), market_d.get("previous_close")
        volume = int(market_d["volume"]) if market_d.get("volume") is not None else None
        avg_volume, avg_window = market_d.get("average_volume"), None
        price_date = None
        notes.append("No stored daily price history for this symbol; market data (if any) is the provider snapshot.")

    if use_db_52w:
        hi, lo, src_52 = price_stats.high_52w, price_stats.low_52w, "database_daily_prices"
    elif provider_52w_ok:
        hi, lo, src_52 = market_d.get("fifty_two_week_high"), market_d.get("fifty_two_week_low"), "provider_snapshot"
    else:
        hi = lo = src_52 = None

    market_data = MarketData(
        current_price=current_price,
        previous_close=previous_close,
        price_date=price_date,
        price_source=price_source,
        currency=profile_d.get("currency") or legacy.get("price_currency"),
        market_cap=market_d.get("market_cap") if market_d.get("market_cap") is not None else legacy.get("market_cap"),
        volume=volume,
        average_volume=avg_volume,
        average_volume_window_days=avg_window,
        fifty_two_week_high=hi,
        fifty_two_week_low=lo,
        fifty_two_week_source=src_52,
        beta=market_d.get("beta"),
        shares_outstanding=snap("shares_outstanding"),
        float_shares=snap("shares_float"),
    )

    # ---- C. valuation ----------------------------------------------------------
    valuation = ValuationMetrics(
        trailing_pe=snap("trailing_pe") if snap("trailing_pe") is not None else val_d.get("trailing_pe"),
        forward_pe=snap("forward_pe") if snap("forward_pe") is not None else val_d.get("forward_pe"),
        price_to_book=val_d.get("price_to_book"),
        price_to_sales=val_d.get("price_to_sales"),
        enterprise_value=val_d.get("enterprise_value")
        if val_d.get("enterprise_value") is not None
        else legacy.get("enterprise_value"),
        enterprise_value_to_ebitda=val_d.get("enterprise_value_to_ebitda"),
        peg_ratio=val_d.get("peg_ratio"),
        peg_ratio_basis=val_d.get("peg_ratio_basis"),
    )

    # ---- D. financial information ---------------------------------------------
    quarterly = [QuarterlyEarningsPoint(**row) for row in (d.get("quarterly_earnings") or [])]
    if not quarterly and snap("quarterly_eps_current") is not None:  # legacy columns
        legacy_q = [(snap("quarterly_eps_current_period"), snap("quarterly_eps_current")),
                    (snap("quarterly_eps_year_ago_period"), snap("quarterly_eps_year_ago"))]
        quarterly = [QuarterlyEarningsPoint(period=p, eps_actual=v) for p, v in legacy_q if p and v is not None]

    annual = [AnnualEarningsPoint(**row) for row in (d.get("annual_earnings") or [])]
    if not annual:  # legacy annual EPS list (year + eps only; no fiscal-year-end date is stored)
        try:
            legacy_hist = json.loads(snap("annual_eps_history_json") or "[]")
        except (TypeError, ValueError):
            legacy_hist = []
        annual = [
            AnnualEarningsPoint(fiscal_year=int(h["year"]), eps=num(h.get("eps")))
            for h in legacy_hist
            if isinstance(h, dict) and h.get("year") is not None
        ]

    financial = FinancialInformation(
        financial_currency=fin_d.get("financial_currency") or legacy.get("financial_currency"),
        revenue=fin_d.get("revenue"),
        revenue_growth=fin_d.get("revenue_growth"),
        gross_profit=fin_d.get("gross_profit"),
        operating_income=fin_d.get("operating_income")
        if fin_d.get("operating_income") is not None
        else (legacy.get("ebit") or {}).get("value"),
        operating_income_period=fin_d.get("operating_income_period") or (legacy.get("ebit") or {}).get("period"),
        net_income=fin_d.get("net_income"),
        earnings_per_share=fin_d.get("eps_trailing") if fin_d.get("eps_trailing") is not None else legacy.get("trailing_eps"),
        earnings_growth=fin_d.get("earnings_growth"),
        quarterly_earnings_history=quarterly,
        annual_earnings_history=annual,
    )

    # ---- E. profitability ---------------------------------------------------------
    profitability = Profitability(
        return_on_equity=snap("return_on_equity_ttm")
        if snap("return_on_equity_ttm") is not None
        else prof_d.get("return_on_equity"),
        return_on_assets=prof_d.get("return_on_assets"),
        gross_margins=prof_d.get("gross_margins"),
        operating_margins=prof_d.get("operating_margins"),
        profit_margins=prof_d.get("profit_margins"),
    )

    # ---- F. balance sheet -------------------------------------------------------------
    de_raw = snap("debt_to_equity_provider_value")
    balance = BalanceSheet(
        total_assets=bal_d.get("total_assets"),
        total_liabilities=bal_d.get("total_liabilities"),
        balance_sheet_period=bal_d.get("period"),
        total_debt=bal_d.get("total_debt") if bal_d.get("total_debt") is not None else legacy.get("total_debt"),
        total_cash=bal_d.get("total_cash") if bal_d.get("total_cash") is not None else legacy.get("total_cash"),
        debt_to_equity=None if de_raw is None else de_raw / 100.0,
        debt_to_equity_provider_value=de_raw,
        current_ratio=bal_d.get("current_ratio"),
        quick_ratio=bal_d.get("quick_ratio"),
    )

    # ---- G. ownership (existing typed columns) -------------------------------------------
    ownership = OwnershipInformation(
        institutional_ownership=snap("percent_institutions"),
        insider_ownership=snap("percent_insiders"),
        institutional_holders_count=snap("institutional_holders_count"),
        shares_outstanding=snap("shares_outstanding"),
        float_shares=snap("shares_float"),
    )

    # ---- H. dividends ------------------------------------------------------------------------
    history = [DividendPoint(**row) for row in (div_d.get("history") or [])]
    rate = div_d.get("rate")
    pays = True if (rate or history or (div_d.get("yield") or 0) > 0) else None
    dividends = DividendInformation(
        pays_dividend=pays,
        dividend_yield=div_d.get("yield"),
        annual_dividend_rate=rate,
        payout_ratio=div_d.get("payout_ratio"),
        ex_dividend_date=div_d.get("ex_dividend_date"),
        last_dividend_value=div_d.get("last_value"),
        last_dividend_date=div_d.get("last_date"),
        dividend_history=history,
    )

    # ---- availability ----------------------------------------------------------------------------
    snapshot_available = snapshot is not None
    snapshot_src = PROVIDER if snapshot_available else None
    price_src_label = "PostgreSQL daily_prices" if use_db_price else (PROVIDER if price_source else None)
    sections = {
        "companyProfile": _availability(
            company_profile,
            ["company_name", "sector", "industry", "exchange", "country", "website", "description", "business_summary"],
            source=f"{snapshot_src or 'stock universe table'}",
        ),
        "marketData": _availability(
            market_data,
            ["current_price", "previous_close", "market_cap", "volume", "average_volume",
             "fifty_two_week_high", "fifty_two_week_low", "beta", "shares_outstanding", "float_shares"],
            source=price_src_label,
        ),
        "valuationMetrics": _availability(
            valuation,
            ["trailing_pe", "forward_pe", "price_to_book", "price_to_sales", "enterprise_value",
             "enterprise_value_to_ebitda", "peg_ratio"],
            source=snapshot_src,
        ),
        "financialInformation": _availability(
            financial,
            ["revenue", "revenue_growth", "gross_profit", "operating_income", "net_income",
             "earnings_per_share", "earnings_growth", "quarterly_earnings_history", "annual_earnings_history"],
            source=snapshot_src,
        ),
        "profitability": _availability(
            profitability,
            ["return_on_equity", "return_on_assets", "gross_margins", "operating_margins", "profit_margins"],
            source=snapshot_src,
        ),
        "balanceSheet": _availability(
            balance,
            ["total_assets", "total_liabilities", "total_debt", "total_cash", "debt_to_equity",
             "current_ratio", "quick_ratio"],
            source=snapshot_src,
        ),
        "ownership": _availability(
            ownership,
            ["institutional_ownership", "insider_ownership", "institutional_holders_count",
             "shares_outstanding", "float_shares"],
            source=snapshot_src,
            note="institutionalHoldersCount is the length of Yahoo's top-holders table (a lower bound).",
        ),
        "dividends": _availability(
            dividends,
            ["dividend_yield", "annual_dividend_rate", "payout_ratio", "ex_dividend_date", "dividend_history"],
            source=snapshot_src,
            note=None
            if pays
            else "The provider reports no dividend data (a non-dividend payer, or not available).",
        ),
    }
    statuses = {s.status for s in sections.values()}
    if not snapshot_available and not use_db_price:
        overall = "unavailable"
    elif statuses == {"complete"}:
        overall = "complete"
    elif statuses == {"unavailable"}:
        overall = "unavailable"
    else:
        overall = "partial"
    if snapshot_available and details is None:
        notes.append(
            "This symbol's snapshot predates the stock-details ingestion; fields it did not store are "
            "reported as missing until the next refresh."
        )
    if not snapshot_available:
        notes.append("No fundamentals snapshot has been ingested for this symbol yet.")

    age = snapshot_age_hours(snapshot, now) if snapshot_available else None
    is_stale = age is None or age > ttl_hours or details is None
    price_is_stale = (
        None if price_stats is None else (now.date() - price_stats.price_date).days > PRICE_STALE_AFTER_DAYS
    )
    fetched_at = _as_utc(snap("fetched_at"))
    as_of = snap("fundamentals_as_of")

    return StockDetailsResponse(
        symbol=symbol,
        universe=universe,
        provider=PROVIDER,
        last_updated=fetched_at.isoformat() if fetched_at else None,
        freshness=DataFreshness(
            fundamentals_fetched_at=fetched_at.isoformat() if fetched_at else None,
            fundamentals_as_of=as_of.isoformat() if as_of else None,
            price_date=price_date,
            price_is_stale=price_is_stale,
            is_stale=bool(is_stale),
            ttl_hours=ttl_hours,
            refresh_status=refresh_status,  # type: ignore[arg-type]
        ),
        data_availability=DataAvailability(
            overall=overall,  # type: ignore[arg-type]
            fundamentals_snapshot_available=snapshot_available,
            price_history_available=price_stats is not None,
            sections=sections,
            notes=notes,
        ),
        company_profile=company_profile,
        market_data=market_data,
        valuation_metrics=valuation,
        financial_information=financial,
        profitability=profitability,
        balance_sheet=balance,
        ownership=ownership,
        dividends=dividends,
    )
