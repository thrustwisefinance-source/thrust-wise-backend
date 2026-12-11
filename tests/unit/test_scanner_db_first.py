"""
Tests for the Set 3 quantitative scanner's database-first inputs and its
missing / invalid / not-applicable / failed-calculation labelling.

GET /api/scanners/quantitative_set3 (scanner=technical_fundamental_composite_scoring) is exercised through the real router with
in-memory SQLite; yfinance functions are replaced by counting fakes so every
test can assert whether Yahoo was (or, more importantly, was NOT) called.
The scoring RULES are unchanged - these tests pin that too.
"""

import datetime
import json
import types
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.exceptions import register_exception_handlers
from app.models import DailyPrice, StockFundamentalsSnapshot
from app.routers import scanners_set3
from app.scanners.set_3_scanners.schemas.quantitative import ScannerRequest
from app.scanners.set_3_scanners.services import scoring_service as sc
from app.scanners.set_3_scanners.services import stock_data_service as sds
from app.scanners.set_3_scanners.quantitative import technical_fundamental_composite as tfcs
from tests.unit.test_stock_details import (
    business_days_ending_today,
    make_info,
    snapshot_kwargs,
    utcnow,
)

S = "/api/scanners/quantitative_set3"


def zigzag_rows(symbol, n=200, *, last_age_days=0):
    """Rising zig-zag closes (RSI well below 70, price above its MA)."""
    days = business_days_ending_today(n)
    rows = []
    for i, ts in enumerate(days):
        close = 100 + 0.2 * i + (1.5 if i % 2 == 0 else -1.5)
        d = ts.date() - datetime.timedelta(days=last_age_days)
        rows.append(DailyPrice(symbol=symbol, date=d, open=close, high=close + 1, low=close - 1,
                               close=close, adjusted_close=close, volume=1000 + i))
    return rows


def ref_sma(values, period):
    return float(np.mean(values[-period:]))


def ref_rsi(values, period):
    """Independent Wilder RSI (plain loop, no numpy diff tricks)."""
    gains, losses = [], []
    for a, b in zip(values[:-1], values[1:]):
        gains.append(max(b - a, 0.0))
        losses.append(max(a - b, 0.0))
    ag = sum(gains[:period]) / period
    al = sum(losses[:period]) / period
    for g, l in zip(gains[period:], losses[period:]):
        ag = (ag * (period - 1) + g) / period
        al = (al * (period - 1) + l) / period
    return 100.0 - 100.0 / (1.0 + ag / al)


@pytest_asyncio.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool,
                                 connect_args={"check_same_thread": False})

    @event.listens_for(engine.sync_engine, "connect")
    def _now(conn, _):
        conn.create_function("now", 0, lambda: "2026-01-01 00:00:00")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


class Live:
    """Counting fake for the two yfinance calls the scanner may make."""

    def __init__(self, monkeypatch, *, info=None, prices=None):
        self.info_calls, self.price_calls = [], []
        self.info, self.prices = info, prices

        async def fake_info(symbol):
            self.info_calls.append(symbol)
            return self.info

        async def fake_hist(symbol, start, end):
            self.price_calls.append(symbol)
            return self.prices

        monkeypatch.setattr(sds.yfinance_client, "fetch_info", fake_info)
        monkeypatch.setattr(sds.yfinance_client, "fetch_price_history_range", fake_hist)


def live_frame(n=200):
    idx = pd.bdate_range(end=pd.Timestamp(utcnow().date()), periods=n)
    close = 100 + 0.2 * np.arange(n) + np.where(np.arange(n) % 2 == 0, 1.5, -1.5)
    return pd.DataFrame({"Close": close}, index=idx)


async def seed(factory, *, snapshots=(), prices=()):
    async with factory() as s:
        for kw in snapshots:
            s.add(StockFundamentalsSnapshot(**kw))
        for group in prices:
            s.add_all(group)
        await s.commit()


@pytest.fixture
def make_client(session_factory):
    def build(db_factory=session_factory):
        app = FastAPI()
        register_exception_handlers(app)
        app.include_router(scanners_set3.router, prefix="/api")

        class BrokenSession:  # connects fine, every query fails (a real outage looks like this)
            async def execute(self, *a, **k):
                raise ConnectionError("database down")

        async def _db():
            if db_factory is None:
                yield BrokenSession()
                return
            async with db_factory() as s:
                yield s

        app.dependency_overrides[get_db] = _db
        return TestClient(app, raise_server_exceptions=False)

    return build


def scan(client, symbols, **params):
    """GET scan of a (patched) universe made of ``symbols``; the endpoint has no symbol input."""
    members = [types.SimpleNamespace(symbol=s, name=f"{s} Inc.", sector=None, industry=None)
               for s in symbols]

    async def fake_universe(db, key):
        return members

    with patch.object(scanners_set3.scanner_universe, "get_stock_universe", fake_universe):
        r = client.get(S, params={"use_cache": "false", "limit": 500, **params})
    assert r.status_code == 200, r.text
    return r.json()


def result_for(payload, symbol):
    return next(r for r in payload["data"]["results"] if r["symbol"] == symbol)


# ---------------------------------------------------------------------------
# Database-first behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fresh_database_inputs_mean_zero_yahoo_calls_and_correct_numbers(session_factory, make_client, monkeypatch):
    rows = zigzag_rows("AAPL")
    await seed(session_factory, snapshots=[snapshot_kwargs(info=make_info(forwardPE=15.0, debtToEquity=50.0))],
               prices=[rows])
    live = Live(monkeypatch)
    payload = scan(make_client(), ["AAPL"])
    r = result_for(payload, "AAPL")

    assert live.info_calls == [] and live.price_calls == []  # served entirely from PostgreSQL
    av = r["dataAvailability"]
    assert av["priceSource"] == "database_daily_prices" and av["fundamentalsSource"] == "database_snapshot"
    assert av["fundamentalsAsOf"]
    assert payload["data"]["summary"]["priceSourceCounts"] == {"database_daily_prices": 1}
    assert payload["data"]["summary"]["fundamentalsSourceCounts"] == {"database_snapshot": 1}

    closes = [row.close for row in rows]  # raw close, same column the live path used ("Close")
    assert r["currentPrice"] == pytest.approx(closes[-1], abs=1e-3)
    assert r["movingAverage"] == pytest.approx(ref_sma(closes, 50), abs=1e-3)
    assert r["rsi"] == pytest.approx(ref_rsi(closes[-150:], 14), abs=0.5)  # fetch window = target obs
    assert r["forwardPe"] == 15.0
    assert r["debtToEquity"] == pytest.approx(0.5) and r["debtToEquityProviderValue"] == 50.0
    assert r["totalScore"] == 4 and r["maxScore"] == 4 and r["calculationStatus"] == "complete"
    assert r["individualScores"] == {"priceAboveMa": 1, "rsiBelowUpper": 1,
                                     "forwardPeBelowThreshold": 1, "debtToEquityBelowThreshold": 1}
    assert r["dataAvailability"]["missingInputs"] == [] and r["dataAvailability"]["invalidInputs"] == []


@pytest.mark.asyncio
async def test_stale_prices_are_refetched_live_but_fundamentals_still_come_from_the_database(
        session_factory, make_client, monkeypatch):
    await seed(session_factory, snapshots=[snapshot_kwargs(info=make_info(forwardPE=15.0, debtToEquity=50.0))],
               prices=[zigzag_rows("AAPL", last_age_days=30)])
    live = Live(monkeypatch, prices=live_frame())
    r = result_for(scan(make_client(), ["AAPL"]), "AAPL")
    assert live.price_calls == ["AAPL"] and live.info_calls == []
    assert r["dataAvailability"]["priceSource"] == "live_yfinance"
    assert r["dataAvailability"]["fundamentalsSource"] == "database_snapshot"
    assert any("days old" in m for m in r["dataAvailability"]["messages"])


@pytest.mark.asyncio
async def test_legacy_or_stale_snapshot_triggers_a_live_fundamentals_fetch(session_factory, make_client, monkeypatch):
    legacy = snapshot_kwargs("OLDV", with_details=False, forward_pe=None, debt_to_equity_provider_value=None)
    stale = snapshot_kwargs("STAL", fetched_at=utcnow() - datetime.timedelta(hours=500))
    await seed(session_factory, snapshots=[legacy, stale], prices=[zigzag_rows("OLDV"), zigzag_rows("STAL")])
    live = Live(monkeypatch, info={"forwardPE": 12.0, "debtToEquity": 30.0})
    payload = scan(make_client(), ["OLDV", "STAL"])
    assert sorted(live.info_calls) == ["OLDV", "STAL"] and live.price_calls == []
    for sym in ("OLDV", "STAL"):
        r = result_for(payload, sym)
        assert r["forwardPe"] == 12.0 and r["debtToEquity"] == pytest.approx(0.3)
        assert r["dataAvailability"]["fundamentalsSource"] == "live_yfinance"
        assert r["dataAvailability"]["priceSource"] == "database_daily_prices"


@pytest.mark.asyncio
async def test_provider_down_falls_back_to_older_stored_snapshot_with_a_message(session_factory, make_client, monkeypatch):
    stale = snapshot_kwargs("STAL", info=make_info(forwardPE=18.0, debtToEquity=80.0),
                            fetched_at=utcnow() - datetime.timedelta(hours=500))
    await seed(session_factory, snapshots=[stale], prices=[zigzag_rows("STAL")])
    Live(monkeypatch, info=None)  # Yahoo returns nothing
    r = result_for(scan(make_client(), ["STAL"]), "STAL")
    assert r["forwardPe"] == 18.0 and r["debtToEquity"] == pytest.approx(0.8)  # not reported as missing
    assert r["dataAvailability"]["fundamentalsSource"] == "database_snapshot"
    assert any("older stored snapshot" in m for m in r["dataAvailability"]["messages"])


@pytest.mark.asyncio
async def test_unknown_symbol_with_nothing_stored_and_no_provider_data_is_labelled_missing_not_failed(
        session_factory, make_client, monkeypatch):
    live = Live(monkeypatch, info=None, prices=None)
    r = result_for(scan(make_client(), ["NOPE"]), "NOPE")
    assert live.info_calls == ["NOPE"] and live.price_calls == ["NOPE"]  # only the live fallback
    assert r["calculationStatus"] == "unavailable" and r["totalScore"] is None
    assert sorted(r["dataAvailability"]["missingInputs"]) == ["debt_to_equity", "forward_pe", "moving_average", "rsi"]
    assert all(r[k]["score"] is None and r[k]["dataIssue"] == "missing" for k in
               ("priceAboveMa", "rsiBelowUpper", "forwardPeBelowThreshold", "debtToEquityBelowThreshold"))
    assert r["dataAvailability"]["priceSource"] is None


@pytest.mark.asyncio
async def test_database_outage_degrades_to_live_only_instead_of_failing(make_client, monkeypatch):
    Live(monkeypatch, info={"forwardPE": 12.0, "debtToEquity": 30.0}, prices=live_frame())
    payload = scan(make_client(db_factory=None), ["AAPL"])
    r = result_for(payload, "AAPL")
    assert r["calculationStatus"] == "complete"
    assert r["dataAvailability"]["priceSource"] == "live_yfinance"
    assert any("fetched live" in n for n in payload["data"]["notes"])


@pytest.mark.asyncio
async def test_preload_is_batched_not_n_plus_one(session_factory, monkeypatch):
    symbols = [f"S{i:02d}" for i in range(40)]
    await seed(session_factory,
               snapshots=[snapshot_kwargs(s, info=make_info(forwardPE=None)) for s in symbols],  # NULLs -> 3rd query
               prices=[zigzag_rows(s, n=160) for s in symbols])
    statements = []
    async with session_factory() as db:
        engine = db.bind.sync_engine

        def count(conn, cursor, statement, *a):
            statements.append(statement)

        event.listen(engine, "before_cursor_execute", count)
        try:
            stored = await sds.load_stored_inputs(db, symbols, 50, 14)
        finally:
            event.remove(engine, "before_cursor_execute", count)
    assert len(statements) <= 3  # prices, snapshots, (null-issue lookup) - independent of symbol count
    assert len(stored.closes) == 40 and len(stored.snapshots) == 40


# ---------------------------------------------------------------------------
# missing / invalid / not applicable / failed calculation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invalid_provider_value_stored_in_database_is_labelled_invalid_not_missing(
        session_factory, make_client, monkeypatch):
    # Yahoo sent forwardPE="Infinity": stored typed column is NULL, field_issues records why.
    kw = snapshot_kwargs("AAPL", info=make_info(forwardPE="Infinity", debtToEquity=50.0))
    assert kw["forward_pe"] is None and json.loads(kw["details_json"])["field_issues"]["forward_pe"] == "invalid"
    await seed(session_factory, snapshots=[kw], prices=[zigzag_rows("AAPL")])
    live = Live(monkeypatch)
    r = result_for(scan(make_client(), ["AAPL"]), "AAPL")
    assert live.info_calls == []
    c = r["forwardPeBelowThreshold"]
    assert (c["status"], c["dataIssue"], c["score"], c["passed"]) == ("unavailable", "invalid", None, None)
    assert r["dataAvailability"]["invalidInputs"] == ["forward_pe"] and r["dataAvailability"]["missingInputs"] == []
    assert r["totalScore"] == 3 and r["calculationStatus"] == "partial" and r["scoreComplete"] is False


@pytest.mark.asyncio
async def test_provider_without_forward_pe_is_missing_and_never_a_failed_condition(session_factory, make_client, monkeypatch):
    kw = snapshot_kwargs("AAPL", info=make_info(forwardPE=None, debtToEquity=50.0))
    await seed(session_factory, snapshots=[kw], prices=[zigzag_rows("AAPL")])
    Live(monkeypatch)
    r = result_for(scan(make_client(), ["AAPL"]), "AAPL")
    c = r["forwardPeBelowThreshold"]
    assert (c["status"], c["dataIssue"], c["score"]) == ("unavailable", "missing", None)
    assert r["individualScores"]["forwardPeBelowThreshold"] is None  # null, NOT 0
    assert r["dataAvailability"]["missingInputs"] == ["forward_pe"]


@pytest.mark.asyncio
async def test_negative_forward_pe_and_negative_equity_are_not_applicable(session_factory, make_client, monkeypatch):
    kw = snapshot_kwargs("AAPL", info=make_info(forwardPE=-8.0, debtToEquity=-120.0))
    await seed(session_factory, snapshots=[kw], prices=[zigzag_rows("AAPL")])
    Live(monkeypatch)
    r = result_for(scan(make_client(), ["AAPL"]), "AAPL")
    for key in ("forwardPeBelowThreshold", "debtToEquityBelowThreshold"):
        assert (r[key]["status"], r[key]["dataIssue"], r[key]["score"]) == ("not_meaningful", "not_applicable", 0)
    assert r["dataAvailability"]["notApplicableInputs"] == ["forward_pe", "debt_to_equity"]
    assert r["dataAvailability"]["missingInputs"] == []
    assert r["totalScore"] == 2  # unchanged methodology: no point awarded for these


def test_live_infinity_is_invalid_and_absent_is_missing():
    assert sds.fundamentals_issues({"forwardPE": "Infinity", "debtToEquity": None}) == ("invalid", "missing")
    assert sds.fundamentals_issues({"forwardPE": 12, "debtToEquity": 50}) == (None, None)
    assert sds.fundamentals_issues(None) == ("missing", "missing")


def params(**kw):
    return tfcs.effective_parameters(ScannerRequest(symbols=["X"], **kw))


def test_flat_prices_are_a_failed_rsi_calculation_not_missing_data():
    idx = pd.bdate_range(end="2026-11-10", periods=120)
    r = sc.score_stock("FLAT", pd.Series(50.0, index=idx), 10.0, 0.4, params())
    c = r.rsi_below_upper
    assert (c.status, c.data_issue, c.score) == ("unavailable", "calculation_failed", None)
    assert "undefined" in c.message and r.data_availability.failed_calculations == ["rsi"]
    assert r.data_availability.missing_inputs == []


def test_too_little_history_is_missing_data():
    idx = pd.bdate_range(end="2026-11-10", periods=20)
    r = sc.score_stock("NEW", pd.Series(np.linspace(10, 12, 20), index=idx), 10.0, 0.4, params())
    assert r.price_above_ma.data_issue == "missing" and r.price_above_ma.score is None
    # 20 closes is enough for RSI(14) (needs 15) but not for the 50-day MA: judged independently
    assert r.rsi_below_upper.data_issue in ("none",) and r.rsi_below_upper.score is not None
    assert r.data_availability.missing_inputs == ["moving_average"]


def test_every_evaluated_condition_explains_why_it_passed_or_failed():
    idx = pd.bdate_range(end="2026-11-10", periods=150)
    close = pd.Series(100 + 0.2 * np.arange(150) + np.where(np.arange(150) % 2 == 0, 1.5, -1.5), index=idx)
    ok = sc.score_stock("OK", close, 10.0, 0.4, params())
    for c in (ok.price_above_ma, ok.rsi_below_upper, ok.forward_pe_below_threshold, ok.debt_to_equity_below_threshold):
        assert c.status == "passed" and c.data_issue == "none" and c.explanation.startswith("Passed:")
        assert c.message is None  # existing field's behaviour is unchanged
    bad = sc.score_stock("BAD", close, 55.5, 2.5, params())
    assert bad.forward_pe_below_threshold.explanation == "Failed: forward P/E 55.50 is at or above the 20 threshold."
    assert bad.debt_to_equity_below_threshold.explanation.startswith("Failed: debt-to-equity 2.50")
    assert bad.total_score == 2


def test_scoring_rules_are_unchanged_for_the_boundary_values():
    idx = pd.bdate_range(end="2026-11-10", periods=150)
    close = pd.Series(100 + 0.2 * np.arange(150) + np.where(np.arange(150) % 2 == 0, 1.5, -1.5), index=idx)
    # strict "below": equal to the threshold does NOT score
    r = sc.score_stock("EQ", close, 20.0, 1.0, params())
    assert r.individual_scores.forward_pe_below_threshold == 0 and r.individual_scores.debt_to_equity_below_threshold == 0
    r = sc.score_stock("LT", close, 19.99, 0.99, params())
    assert r.individual_scores.forward_pe_below_threshold == 1 and r.individual_scores.debt_to_equity_below_threshold == 1


def test_calculation_version_was_bumped_so_old_cache_entries_are_not_reused():
    assert tfcs.CALCULATION_VERSION == "tfcs-1.1.0"
