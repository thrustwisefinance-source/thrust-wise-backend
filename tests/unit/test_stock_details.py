"""
Tests for GET /api/scanners/stocks/{symbol} and its ingestion/refresh plumbing.

Real router + real SQL against in-memory SQLite. Yahoo is never contacted:
sockets are blocked and every provider function is replaced by a fake that
fails the test if it is called when it must not be.
"""

import asyncio
import datetime
import json
import socket

import numpy as np
import pandas as pd
import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.exceptions import register_exception_handlers
from app.models import DailyPrice, StockFundamentalsSnapshot, StockUniverseMember
from app.routers import scanners
from app.scanners import data as scanner_data
from app.scanners import stock_details as sd
from app.scanners import stock_details_service as svc

UTC = datetime.timezone.utc


def utcnow():
    return datetime.datetime.now(UTC)


# ---------------------------------------------------------------------------
# Realistic provider payloads (what yfinance returns), used end-to-end
# ---------------------------------------------------------------------------


def make_info(**over):
    info = {
        "longName": "Apple Inc.",
        "sector": "Technology",
        "industry": "Consumer Electronics",
        "country": "United States",
        "website": "https://www.apple.com",
        "longBusinessSummary": "Apple designs phones. It also sells services. Third sentence here.",
        "fullExchangeName": "NasdaqGS",
        "currency": "USD",
        "financialCurrency": "USD",
        "quoteType": "EQUITY",
        "currentPrice": 200.0,
        "previousClose": 198.0,
        "volume": 50_000_000,
        "averageVolume": 55_000_000,
        "fiftyTwoWeekHigh": 220.0,
        "fiftyTwoWeekLow": 150.0,
        "beta": 1.25,
        "marketCap": 3.0e12,
        "sharesOutstanding": 15.0e9,
        "floatShares": 14.9e9,
        "trailingPE": 31.5,
        "forwardPE": 27.0,
        "priceToBook": 45.0,
        "priceToSalesTrailing12Months": 7.5,
        "enterpriseValue": 3.1e12,
        "enterpriseToEbitda": 22.0,
        "pegRatio": None,
        "trailingPegRatio": 2.4,
        "totalRevenue": 4.0e11,
        "revenueGrowth": 0.06,
        "grossProfits": 1.8e11,
        "netIncomeToCommon": 1.0e11,
        "trailingEps": 6.4,
        "earningsGrowth": 0.1,
        "returnOnEquity": 1.5,
        "returnOnAssets": 0.22,
        "grossMargins": 0.45,
        "operatingMargins": 0.31,
        "profitMargins": 0.25,
        "totalDebt": 1.0e11,
        "totalCash": 6.0e10,
        "debtToEquity": 154.6,  # Yahoo: percent
        "currentRatio": 0.87,
        "quickRatio": 0.83,
        "heldPercentInstitutions": 0.62,
        "heldPercentInsiders": 0.02,
        "dividendRate": 1.0,
        "dividendYield": 0.5,  # Yahoo's (percent) unit - must NOT be used directly
        "payoutRatio": 0.15,
        "exDividendDate": 1_760_000_000,
        "lastDividendValue": 0.25,
        "lastDividendDate": 1_760_000_000,
    }
    info.update(over)
    return info


def make_income_df():
    cols = pd.to_datetime(["2025-09-30", "2024-09-30", "2023-09-30"])
    return pd.DataFrame(
        {
            cols[0]: [6.4, 4.0e11, 1.0e11, 1.3e11],
            cols[1]: [6.1, 3.9e11, 9.7e10, 1.2e11],
            cols[2]: [6.0, 3.8e11, 9.6e10, 1.1e11],
        },
        index=["Diluted EPS", "Total Revenue", "Net Income", "Operating Income"],
    )


def make_balance_df():
    cols = pd.to_datetime(["2025-09-30", "2024-09-30"])
    return pd.DataFrame(
        {cols[0]: [3.6e11, 2.9e11], cols[1]: [3.5e11, 2.8e11]},
        index=["Total Assets", "Total Liabilities Net Minority Interest"],
    )


def make_earnings_df():
    idx = pd.to_datetime(["2026-01-30", "2025-10-30", "2025-07-31", "2099-01-01"]).tz_localize("America/New_York")
    return pd.DataFrame(
        {"EPS Estimate": [2.1, 1.7, 1.4, 2.0], "Reported EPS": [2.4, 1.85, 1.57, np.nan], "Surprise(%)": [14.0, 8.8, 12.1, np.nan]},
        index=idx,
    )


def make_dividends():
    idx = pd.to_datetime(["2025-02-10", "2025-05-12", "2025-08-11"]).tz_localize("America/New_York")
    return pd.Series([0.25, 0.25, 0.26], index=idx)


def make_details(info=None):
    return sd.extract_stock_details(
        info or make_info(), make_income_df(), make_balance_df(), make_earnings_df(), make_dividends()
    )


def snapshot_kwargs(symbol="AAPL", *, info=None, fetched_at=None, with_details=True, **over):
    info = info or make_info()
    kw = dict(
        symbol=symbol,
        company_name=info["longName"],
        sector=info["sector"],
        industry=info["industry"],
        shares_outstanding=info["sharesOutstanding"],
        shares_float=info["floatShares"],
        percent_institutions=0.62,
        percent_insiders=0.02,
        institutional_holders_count=10,
        return_on_equity_ttm=1.5,
        annual_eps_history_json=json.dumps([{"year": 2024, "eps": 6.1}, {"year": 2025, "eps": 6.4}]),
        fetched_at=fetched_at or utcnow(),
        fundamentals_as_of=datetime.date(2025, 12, 31),
        **sd.extract_typed_scanner_columns(info),
    )
    if with_details:
        kw["details_json"] = json.dumps(make_details(info))
        kw["details_schema_version"] = sd.DETAILS_SCHEMA_VERSION
    kw.update(over)
    return kw


def business_days_ending_today(n):
    end = pd.Timestamp(utcnow().date())
    while end.weekday() >= 5:
        end -= pd.Timedelta(days=1)
    return list(pd.bdate_range(end=end, periods=n))


def price_rows(symbol, n=290, start_price=100.0):
    rows = []
    for i, ts in enumerate(business_days_ending_today(n)):
        close = start_price + i * 0.2
        rows.append(
            DailyPrice(symbol=symbol, date=ts.date(), open=close, high=close + 1, low=close - 1,
                       close=close, adjusted_close=close, volume=1_000_000 + i)
        )
    return rows


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def session_factory(monkeypatch):
    engine = create_async_engine(
        "sqlite+aiosqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )

    @event.listens_for(engine.sync_engine, "connect")
    def _now(dbapi_conn, _):
        dbapi_conn.create_function("now", 0, lambda: "2026-01-01 00:00:00")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(scanner_data, "AsyncSessionLocal", factory)  # refresh_single_symbol writes here
    svc._inflight.clear()
    svc._last_attempt.clear()
    yield factory
    await engine.dispose()


async def seed(factory, *, snapshots=(), prices=(), members=None):
    async with factory() as s:
        s.add_all(
            members
            if members is not None
            else [
                StockUniverseMember(universe="sp500", symbol="AAPL", name="Apple Inc.", sector="Information Technology",
                                    industry="Technology Hardware", exchange="US", is_current=True),
                StockUniverseMember(universe="sp500", symbol="MSFT", name="Microsoft Corp.", sector="Information Technology",
                                    industry="Software", exchange="US", is_current=True),
                StockUniverseMember(universe="sp500", symbol="NEWCO", name="New Co", sector="Financials",
                                    industry="Banks", exchange="US", is_current=True),
            ]
        )
        for kw in snapshots:
            s.add(StockFundamentalsSnapshot(**kw))
        for group in prices:
            s.add_all(group)
        await s.commit()


@pytest.fixture
def no_provider(monkeypatch):
    """Any provider/refresh call fails the test."""
    calls = []

    async def boom(symbol):
        calls.append(symbol)
        raise AssertionError(f"provider refresh attempted for {symbol}")

    monkeypatch.setattr(scanner_data, "refresh_single_symbol", boom)
    return calls


@pytest.fixture
def client(session_factory, monkeypatch):
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(scanners.router, prefix="/api")

    async def _db():
        async with session_factory() as s:
            yield s

    app.dependency_overrides[get_db] = _db

    def _blocked(*a, **k):
        raise AssertionError("network access attempted")

    with TestClient(app) as c:
        monkeypatch.setattr(socket.socket, "connect", _blocked)
        yield c


def details(client, symbol):
    return client.get(f"/api/scanners/stocks/{symbol}")


# ---------------------------------------------------------------------------
# Extraction (ingestion side) - pure functions
# ---------------------------------------------------------------------------


def test_extraction_maps_yfinance_fields_and_is_json_safe():
    d = make_details()
    json.dumps(d, allow_nan=False)  # no NaN/inf anywhere
    assert d["schema_version"] == sd.DETAILS_SCHEMA_VERSION
    assert d["profile"]["country"] == "United States" and d["profile"]["exchange_name"] == "NasdaqGS"
    assert d["valuation"]["forward_pe"] == 27.0 and d["valuation"]["enterprise_value_to_ebitda"] == 22.0
    assert d["financials"]["operating_income"] == 1.3e11
    assert d["financials"]["operating_income_period"] == "2025-09-30"
    assert d["balance_sheet"]["total_assets"] == 3.6e11
    assert d["balance_sheet"]["total_liabilities"] == 2.9e11


def test_peg_prefers_forward_and_labels_trailing_fallback():
    assert make_details()["valuation"]["peg_ratio"] == 2.4
    assert make_details()["valuation"]["peg_ratio_basis"] == "trailing"
    d = make_details(make_info(pegRatio=1.8))
    assert (d["valuation"]["peg_ratio"], d["valuation"]["peg_ratio_basis"]) == (1.8, "forward")
    d = make_details(make_info(pegRatio=None, trailingPegRatio=None))
    assert d["valuation"]["peg_ratio"] is None and d["valuation"]["peg_ratio_basis"] is None


def test_dividend_yield_is_derived_not_taken_from_yahoos_percent_field():
    d = make_details()["dividends"]
    assert d["yield"] == pytest.approx(1.0 / 200.0)  # 0.5%, NOT 0.5 (Yahoo's percent unit)
    assert d["rate"] == 1.0
    assert [h["amount"] for h in d["history"]] == [0.25, 0.25, 0.26]
    assert d["ex_dividend_date"] == "2025-10-09"  # epoch -> ISO date


def test_non_dividend_payer_has_no_fabricated_dividend_data():
    info = make_info(dividendRate=None, dividendYield=None, payoutRatio=None, exDividendDate=None,
                     lastDividendValue=None, lastDividendDate=None)
    d = sd.extract_stock_details(info, make_income_df(), make_balance_df(), make_earnings_df(), None)
    assert d["dividends"]["yield"] is None and d["dividends"]["rate"] is None
    assert d["dividends"]["history"] == []


def test_quarterly_history_skips_unreported_quarters_and_annual_history_has_revenue():
    d = make_details()
    q = d["quarterly_earnings"]
    assert [r["period"] for r in q] == ["2026-01-30", "2025-10-30", "2025-07-31"]  # 2099 upcoming row dropped
    assert q[0]["eps_actual"] == 2.4 and q[0]["eps_estimate"] == 2.1
    a = d["annual_earnings"]
    assert [r["fiscal_year"] for r in a] == [2023, 2024, 2025]
    assert a[-1] == {"period": "2025-09-30", "fiscal_year": 2025, "eps": 6.4, "revenue": 4.0e11, "net_income": 1.0e11}


@pytest.mark.parametrize(
    "raw,expected",
    [(12.5, "ok"), (None, "missing"), (float("nan"), "missing"), ("N/A", "missing"), ("", "missing"),
     ("Infinity", "invalid"), (float("inf"), "invalid"), ("garbage", "invalid"), (True, "invalid")],
)
def test_classify_raw_separates_missing_from_invalid(raw, expected):
    assert sd.classify_raw(raw) == expected


def test_near_empty_info_is_not_a_company():
    assert sd.info_has_substance({"trailingPegRatio": None}) is False
    assert sd.info_has_substance({}) is False and sd.info_has_substance(None) is False
    assert sd.info_has_substance({"longName": "X Corp"}) is True


def test_price_stats_from_stored_rows():
    rows = [(r.date, r.high, r.low, r.close, r.volume) for r in price_rows("AAPL", 290)]
    st = sd.compute_price_stats(rows)
    assert st.current_price == rows[-1][3] and st.previous_close == rows[-2][3]
    assert st.volume == rows[-1][4]
    assert st.average_volume_window_days == 63
    assert st.average_volume == pytest.approx(np.mean([r[4] for r in rows[-63:]]))
    cutoff = rows[-1][0] - datetime.timedelta(days=365)
    in_window = [r for r in rows if r[0] >= cutoff]
    assert st.high_52w == max(r[1] for r in in_window) and st.low_52w == min(r[2] for r in in_window)
    assert sd.compute_price_stats([]) is None


def test_price_stats_ignore_zero_placeholder_highs_and_lows():
    d = datetime.date(2026, 1, 5)
    rows = [(d - datetime.timedelta(days=2), 0.0, 0.0, 10.0, 0), (d - datetime.timedelta(days=1), 12.0, 9.0, 11.0, 100),
            (d, 0.0, 0.0, 10.5, 200)]
    st = sd.compute_price_stats(rows)
    assert (st.high_52w, st.low_52w) == (12.0, 9.0)
    assert st.average_volume == 150.0  # zero-volume placeholder bar excluded


# ---------------------------------------------------------------------------
# Endpoint contract
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_details_served_from_database_without_any_provider_call(client, session_factory, no_provider):
    await seed(session_factory, snapshots=[snapshot_kwargs()], prices=[price_rows("AAPL")])
    r = details(client, "AAPL")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["success"] is True
    d = body["data"]
    assert no_provider == []
    assert (d["symbol"], d["universe"], d["provider"]) == ("AAPL", "sp500", "Yahoo Finance via yfinance")
    assert d["lastUpdated"] and d["freshness"]["refreshStatus"] == "not_needed" and d["freshness"]["isStale"] is False

    assert d["companyProfile"]["country"] == "United States"
    assert d["companyProfile"]["exchange"] == "NasdaqGS"  # provider value preferred over the universe's "US"
    assert d["companyProfile"]["description"].startswith("Apple designs phones.")
    assert d["companyProfile"]["businessSummary"] == "Apple designs phones. It also sells services."

    m = d["marketData"]  # price/volume/52w come from daily_prices, not the provider snapshot
    last = price_rows("AAPL")[-1]
    assert m["priceSource"] == "database_daily_prices" and m["fiftyTwoWeekSource"] == "database_daily_prices"
    assert m["currentPrice"] == last.close and m["volume"] == last.volume and m["priceDate"] == last.date.isoformat()
    assert m["beta"] == 1.25 and m["marketCap"] == 3.0e12 and m["floatShares"] == 14.9e9

    assert d["valuationMetrics"]["forwardPe"] == 27.0 and d["valuationMetrics"]["pegRatioBasis"] == "trailing"
    assert d["financialInformation"]["revenue"] == 4.0e11
    assert len(d["financialInformation"]["quarterlyEarningsHistory"]) == 3
    assert d["financialInformation"]["annualEarningsHistory"][-1]["fiscalYear"] == 2025
    assert d["profitability"]["profitMargins"] == 0.25
    assert d["balanceSheet"]["debtToEquity"] == pytest.approx(1.546)  # ratio, not Yahoo's percent
    assert d["balanceSheet"]["debtToEquityProviderValue"] == 154.6
    assert d["ownership"]["institutionalOwnership"] == 0.62 and d["ownership"]["institutionalHoldersCount"] == 10
    assert d["dividends"]["paysDividend"] is True
    assert d["dividends"]["dividendYield"] == pytest.approx(0.005)
    assert [p["amount"] for p in d["dividends"]["dividendHistory"]] == [0.25, 0.25, 0.26]

    av = d["dataAvailability"]
    assert av["fundamentalsSnapshotAvailable"] is True and av["priceHistoryAvailable"] is True
    assert set(av["sections"]) == {"companyProfile", "marketData", "valuationMetrics", "financialInformation",
                                   "profitability", "balanceSheet", "ownership", "dividends"}
    assert av["sections"]["marketData"]["source"] == "PostgreSQL daily_prices"


@pytest.mark.asyncio
async def test_missing_fields_are_null_and_listed_not_invented(client, session_factory, no_provider):
    info = make_info(beta=None, pegRatio=None, trailingPegRatio=None, returnOnAssets=None, quickRatio=None,
                     dividendRate=None, dividendYield=None, payoutRatio=None, exDividendDate=None,
                     lastDividendValue=None, lastDividendDate=None, country=None)
    kw = snapshot_kwargs(info=info)
    d0 = json.loads(kw["details_json"])
    d0["dividends"]["history"] = []
    kw["details_json"] = json.dumps(d0)
    await seed(session_factory, snapshots=[kw], prices=[price_rows("AAPL")])
    r = details(client, "AAPL")
    assert r.status_code == 200
    d = r.json()["data"]
    assert d["marketData"]["beta"] is None and d["profitability"]["returnOnAssets"] is None
    assert d["valuationMetrics"]["pegRatio"] is None and d["balanceSheet"]["quickRatio"] is None
    assert d["companyProfile"]["country"] is None
    sec = d["dataAvailability"]["sections"]
    assert "beta" in sec["marketData"]["missingFields"] and sec["marketData"]["status"] == "partial"
    assert "pegRatio" in sec["valuationMetrics"]["missingFields"]
    assert sec["dividends"]["status"] == "unavailable" and d["dividends"]["paysDividend"] is None
    assert d["dividends"]["dividendYield"] is None and d["dividends"]["dividendHistory"] == []
    assert d["dataAvailability"]["overall"] == "partial"
    assert r.json()["message"]  # tells the client some fields are unavailable


@pytest.mark.asyncio
async def test_no_stored_prices_falls_back_to_labelled_provider_snapshot(client, session_factory, no_provider):
    await seed(session_factory, snapshots=[snapshot_kwargs()])  # no daily_prices rows
    d = details(client, "AAPL").json()["data"]
    m = d["marketData"]
    assert m["priceSource"] == "provider_snapshot" and m["currentPrice"] == 200.0 and m["priceDate"] is None
    assert m["fiftyTwoWeekSource"] == "provider_snapshot" and m["fiftyTwoWeekHigh"] == 220.0
    assert d["dataAvailability"]["priceHistoryAvailable"] is False
    assert any("No stored daily price history" in n for n in d["dataAvailability"]["notes"])


@pytest.mark.asyncio
async def test_short_price_history_prefers_provider_52_week_range(client, session_factory, no_provider):
    await seed(session_factory, snapshots=[snapshot_kwargs()], prices=[price_rows("AAPL", n=60)])
    m = details(client, "AAPL").json()["data"]["marketData"]
    assert m["priceSource"] == "database_daily_prices"  # price itself still from the DB
    assert m["fiftyTwoWeekSource"] == "provider_snapshot" and m["fiftyTwoWeekHigh"] == 220.0


@pytest.mark.asyncio
async def test_unknown_symbol_is_404_envelope_with_no_provider_call(client, session_factory, no_provider):
    await seed(session_factory, snapshots=[snapshot_kwargs()])
    r = details(client, "INVALID")
    assert r.status_code == 404
    assert r.json()["success"] is False and r.json()["data"] is None
    assert "INVALID" in r.json()["message"] and "not found" in r.json()["message"]
    assert no_provider == []


@pytest.mark.asyncio
async def test_malformed_symbol_is_422(client, session_factory, no_provider):
    await seed(session_factory)
    for bad in ("%5EGSPC", "TOOLONGSYMBOL1", "A%20B"):
        r = details(client, bad)
        assert r.status_code == 422, bad
        assert r.json()["success"] is False
    assert no_provider == []


@pytest.mark.asyncio
async def test_symbol_is_case_insensitive(client, session_factory, no_provider):
    await seed(session_factory, snapshots=[snapshot_kwargs()])
    assert details(client, "aapl").json()["data"]["symbol"] == "AAPL"


@pytest.mark.asyncio
async def test_stale_member_dropped_from_index_but_with_snapshot_is_still_served(client, session_factory, no_provider):
    members = [StockUniverseMember(universe="sp500", symbol="OLD", name="Old Co", sector="Financials",
                                   exchange="US", is_current=False)]
    await seed(session_factory, members=members,
               snapshots=[snapshot_kwargs("OLD", info=make_info(longName="Old Co"))])
    assert details(client, "OLD").status_code == 200


@pytest.mark.asyncio
async def test_legacy_snapshot_reports_old_columns_and_flags_the_rest_as_missing(client, session_factory, monkeypatch):
    legacy = snapshot_kwargs(with_details=False, forward_pe=None, trailing_pe=None, debt_to_equity_provider_value=None,
                             valuation_inputs_json=json.dumps({"market_cap": 2.9e12, "total_debt": 1.1e11,
                                                               "total_cash": 5.0e10, "trailing_eps": 6.0,
                                                               "ebit": {"value": 1.2e11, "period": "2024-09-30"}}))
    await seed(session_factory, snapshots=[legacy])
    monkeypatch.setattr(svc.settings, "stock_details_on_demand_refresh", False)
    d = details(client, "AAPL").json()["data"]
    assert d["freshness"]["refreshStatus"] == "disabled" and d["freshness"]["isStale"] is True
    assert d["marketData"]["marketCap"] == 2.9e12  # reused from valuation_inputs_json
    assert d["balanceSheet"]["totalDebt"] == 1.1e11 and d["financialInformation"]["operatingIncome"] == 1.2e11
    assert d["ownership"]["institutionalOwnership"] == 0.62 and d["profitability"]["returnOnEquity"] == 1.5
    assert d["financialInformation"]["annualEarningsHistory"][0]["fiscalYear"] == 2024  # legacy EPS list reused
    assert d["valuationMetrics"]["forwardPe"] is None and d["marketData"]["beta"] is None
    assert any("predates" in n for n in d["dataAvailability"]["notes"])


# ---------------------------------------------------------------------------
# Refresh strategy (service level)
# ---------------------------------------------------------------------------


def fake_refresh_writing(factory, calls, *, ok=True, info=None):
    async def refresh(symbol):
        calls.append(symbol)
        if not ok:
            return False
        async with factory() as s:
            existing = await s.scalar(select(StockFundamentalsSnapshot).where(StockFundamentalsSnapshot.symbol == symbol))
            kw = snapshot_kwargs(symbol, info=info or make_info(longName=f"{symbol} Corp"))
            if existing:
                for k, v in kw.items():
                    setattr(existing, k, v)
            else:
                s.add(StockFundamentalsSnapshot(**kw))
            await s.commit()
        return True

    return refresh


@pytest.mark.asyncio
async def test_missing_snapshot_is_filled_once_then_served_from_db(session_factory, monkeypatch):
    await seed(session_factory)
    calls = []
    monkeypatch.setattr(scanner_data, "refresh_single_symbol", fake_refresh_writing(session_factory, calls))
    async with session_factory() as db:
        first = await svc.get_stock_details(db, "NEWCO")
        second = await svc.get_stock_details(db, "NEWCO")
    assert first.freshness.refresh_status == "refreshed" and first.company_profile.company_name == "NEWCO Corp"
    assert second.freshness.refresh_status == "not_needed"
    assert calls == ["NEWCO"]  # exactly one provider pull, second request served from PostgreSQL


@pytest.mark.asyncio
async def test_stale_snapshot_is_served_immediately_and_refreshed_in_background(session_factory, monkeypatch):
    old = utcnow() - datetime.timedelta(hours=svc.settings.stock_details_ttl_hours + 5)
    await seed(session_factory, snapshots=[snapshot_kwargs(fetched_at=old)])
    calls = []
    gate = asyncio.Event()
    inner = fake_refresh_writing(session_factory, calls, info=make_info(longName="Apple Refreshed"))

    async def slow(symbol):
        await gate.wait()
        return await inner(symbol)

    monkeypatch.setattr(scanner_data, "refresh_single_symbol", slow)
    async with session_factory() as db:
        res = await svc.get_stock_details(db, "AAPL")
        assert res.freshness.refresh_status == "refresh_scheduled" and res.freshness.is_stale is True
        assert res.company_profile.company_name == "Apple Inc."  # old data returned without waiting
        gate.set()
        await asyncio.gather(*svc._inflight.values())
    async with session_factory() as db:
        res2 = await svc.get_stock_details(db, "AAPL")
    assert res2.company_profile.company_name == "Apple Refreshed" and res2.freshness.is_stale is False
    assert calls == ["AAPL"]


@pytest.mark.asyncio
async def test_concurrent_requests_share_one_refresh(session_factory, monkeypatch):
    await seed(session_factory)
    calls = []
    inner = fake_refresh_writing(session_factory, calls)

    async def slow(symbol):
        await asyncio.sleep(0.05)
        return await inner(symbol)

    monkeypatch.setattr(scanner_data, "refresh_single_symbol", slow)

    async def one():
        async with session_factory() as db:
            return await svc.get_stock_details(db, "NEWCO")

    results = await asyncio.gather(one(), one(), one())
    assert calls == ["NEWCO"]
    assert all(r.company_profile.company_name == "NEWCO Corp" for r in results)


@pytest.mark.asyncio
async def test_failed_refresh_does_not_break_the_response_and_triggers_cooldown(session_factory, monkeypatch):
    await seed(session_factory)
    calls = []
    monkeypatch.setattr(scanner_data, "refresh_single_symbol", fake_refresh_writing(session_factory, calls, ok=False))
    async with session_factory() as db:
        a = await svc.get_stock_details(db, "NEWCO")
        b = await svc.get_stock_details(db, "NEWCO")
    assert a.freshness.refresh_status == "refresh_failed"
    # no fundamentals and no prices at all -> "unavailable" overall, yet the universe's own fields still show
    assert a.data_availability.overall == "unavailable" and a.data_availability.fundamentals_snapshot_available is False
    assert a.data_availability.sections["companyProfile"].status == "partial"
    assert a.company_profile.company_name == "New Co" and a.company_profile.sector == "Financials"  # universe fallback
    assert a.market_data.current_price is None and a.valuation_metrics.forward_pe is None
    assert b.freshness.refresh_status == "cooldown"
    assert calls == ["NEWCO"]  # the failing symbol is not hammered


@pytest.mark.asyncio
async def test_refresh_timeout_keeps_running_in_background(session_factory, monkeypatch):
    await seed(session_factory)
    calls = []
    inner = fake_refresh_writing(session_factory, calls)

    async def slow(symbol):
        await asyncio.sleep(0.2)
        return await inner(symbol)

    monkeypatch.setattr(scanner_data, "refresh_single_symbol", slow)
    monkeypatch.setattr(svc.settings, "stock_details_refresh_timeout_seconds", 0.02)
    async with session_factory() as db:
        res = await svc.get_stock_details(db, "NEWCO")
        assert res.freshness.refresh_status == "refresh_scheduled"
        await asyncio.gather(*svc._inflight.values())
    assert calls == ["NEWCO"]


@pytest.mark.asyncio
async def test_cooldown_is_respected_across_replicas_via_the_snapshot_row(session_factory, no_provider):
    old = utcnow() - datetime.timedelta(hours=100)
    await seed(session_factory, snapshots=[snapshot_kwargs(fetched_at=old, last_refresh_attempt_at=utcnow(),
                                                           last_refresh_error="provider returned no data")])
    async with session_factory() as db:
        res = await svc.get_stock_details(db, "AAPL")
    assert res.freshness.refresh_status == "cooldown" and res.freshness.is_stale is True


@pytest.mark.asyncio
async def test_fresh_snapshot_never_triggers_a_provider_call(session_factory, no_provider):
    await seed(session_factory, snapshots=[snapshot_kwargs()])
    async with session_factory() as db:
        for _ in range(3):
            assert (await svc.get_stock_details(db, "AAPL")).freshness.refresh_status == "not_needed"
    assert no_provider == []


# ---------------------------------------------------------------------------
# Ingestion: refresh_single_symbol (real function, fake provider)
# ---------------------------------------------------------------------------


def patch_provider(monkeypatch, *, info, fail=False):
    yc = scanner_data.yfinance_client

    async def fi(symbol):
        return None if fail else info

    async def none(*a, **k):
        return None

    async def inc(symbol):
        return None if fail else make_income_df()

    async def bal(symbol):
        return None if fail else make_balance_df()

    async def earn(symbol, limit=16):
        return None if fail else make_earnings_df()

    async def div(symbol):
        return None if fail else make_dividends()

    monkeypatch.setattr(yc, "fetch_info", fi)
    monkeypatch.setattr(yc, "fetch_annual_income_stmt", inc)
    monkeypatch.setattr(yc, "fetch_balance_sheet", bal)
    monkeypatch.setattr(yc, "fetch_earnings_dates", earn)
    monkeypatch.setattr(yc, "fetch_dividends", div)
    monkeypatch.setattr(yc, "fetch_institutional_holders", none)
    monkeypatch.setattr(yc, "fetch_growth_estimates", none)


async def count_snapshots(factory, symbol):
    async with factory() as s:
        return await s.scalar(select(func.count()).select_from(StockFundamentalsSnapshot)
                              .where(StockFundamentalsSnapshot.symbol == symbol))


@pytest.mark.asyncio
async def test_refresh_single_symbol_upserts_without_duplicates_and_fills_new_columns(session_factory, monkeypatch):
    patch_provider(monkeypatch, info=make_info())
    assert await scanner_data.refresh_single_symbol("AAPL") is True
    assert await scanner_data.refresh_single_symbol("AAPL") is True
    assert await count_snapshots(session_factory, "AAPL") == 1  # no duplicate rows
    async with session_factory() as s:
        row = await s.scalar(select(StockFundamentalsSnapshot).where(StockFundamentalsSnapshot.symbol == "AAPL"))
    assert (row.forward_pe, row.trailing_pe, row.debt_to_equity_provider_value) == (27.0, 31.5, 154.6)
    assert row.details_schema_version == sd.DETAILS_SCHEMA_VERSION and row.last_refresh_error is None
    assert row.valuation_inputs_json and row.annual_eps_history_json  # existing columns still written
    assert json.loads(row.details_json)["profile"]["country"] == "United States"


@pytest.mark.asyncio
async def test_failed_refresh_keeps_good_data_and_does_not_make_it_look_fresh(session_factory, monkeypatch):
    old = utcnow() - datetime.timedelta(hours=100)
    await seed(session_factory, snapshots=[snapshot_kwargs(fetched_at=old)])
    patch_provider(monkeypatch, info=None, fail=True)
    assert await scanner_data.refresh_single_symbol("AAPL") is False
    async with session_factory() as s:
        row = await s.scalar(select(StockFundamentalsSnapshot).where(StockFundamentalsSnapshot.symbol == "AAPL"))
    assert row.forward_pe == 27.0 and row.company_name == "Apple Inc."  # untouched
    assert row.last_refresh_error and row.last_refresh_attempt_at is not None
    fetched = row.fetched_at if row.fetched_at.tzinfo else row.fetched_at.replace(tzinfo=UTC)
    assert abs((fetched - old).total_seconds()) < 2  # fetched_at NOT bumped by the failed attempt
    assert sd.snapshot_age_hours(row, utcnow()) > 99


@pytest.mark.asyncio
async def test_invalid_symbol_with_near_empty_info_is_a_failure_not_a_snapshot(session_factory, monkeypatch):
    patch_provider(monkeypatch, info={"trailingPegRatio": None}, fail=False)
    yc = scanner_data.yfinance_client

    async def none(*a, **k):
        return None

    for name in ("fetch_annual_income_stmt", "fetch_balance_sheet", "fetch_earnings_dates", "fetch_dividends"):
        monkeypatch.setattr(yc, name, none)
    assert await scanner_data.refresh_single_symbol("ZZZZ") is False
    assert await count_snapshots(session_factory, "ZZZZ") == 0


# ---------------------------------------------------------------------------
# Backward compatibility: the listing is unchanged
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_listing_endpoint_is_unchanged_and_still_lightweight(client, session_factory, no_provider):
    await seed(session_factory, snapshots=[snapshot_kwargs()])
    r = client.get("/api/scanners/stocks", params={"universe": "sp500", "limit": 2})
    assert r.status_code == 200
    d = r.json()["data"]
    assert set(d) == {"universe", "universeLabel", "totalStocks", "limit", "offset", "hasNext", "hasPrevious", "stocks"}
    assert set(d["stocks"][0]) == {"symbol", "name", "sector", "industry", "exchange"}
    assert d["totalStocks"] == 3 and d["hasNext"] is True and d["hasPrevious"] is False
    assert no_provider == []


@pytest.mark.asyncio
async def test_details_route_does_not_shadow_listing_or_canslim_routes(client, session_factory, no_provider):
    await seed(session_factory)
    assert client.get("/api/scanners/stocks").status_code == 200
    assert client.get("/api/scanners/universes").status_code == 200
