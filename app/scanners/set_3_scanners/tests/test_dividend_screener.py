"""
Tests for the Dividend Stock Screener
(GET /api/scanners/quantitative_set3?scanner=dividend_stock_screener).

Fixture data only: no network, no real database (in-memory SQLite where a session is
needed), yfinance is replaced by fakes. ``TODAY`` is fixed so every test is deterministic.
"""

import datetime
import os
import types

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://u:p@localhost:5432/test")
os.environ.setdefault("EODHD_API_TOKEN", "test")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import event  # noqa: E402
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app.database import Base, get_db  # noqa: E402
from app.exceptions import register_exception_handlers  # noqa: E402
from app.models import DailyPrice, StockFundamentalsSnapshot  # noqa: E402
from app.routers import scanners_set3  # noqa: E402
from app.scanners.set_3_scanners.quantitative import dividend_screener as divs  # noqa: E402
from app.scanners.set_3_scanners.schemas.dividend import DividendScreenerResponse  # noqa: E402
from app.scanners.set_3_scanners.services import cache_service  # noqa: E402
from app.scanners.set_3_scanners.services import dividend_data_service as dds  # noqa: E402
from app.schemas.common import ApiResponse  # noqa: E402
from tests.unit.test_stock_details import make_info, snapshot_kwargs, utcnow  # noqa: E402

TODAY = datetime.date(2026, 1, 20)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def make_history(first_year=2021, last_year=2025, per_year=4, base=0.50, growth=0.05, months=(2, 5, 8, 11)):
    rows = []
    for k, year in enumerate(range(first_year, last_year + 1)):
        amount = round(base * (1 + growth) ** k, 6)
        for m in months[:per_year]:
            rows.append({"ex_date": datetime.date(year, m, 15).isoformat(), "amount": amount})
    return rows


def inputs(symbol="AAA", **over):
    base = dict(
        symbol=symbol, company_name=f"{symbol} Inc.", sector="Utilities", industry="Regulated Electric",
        current_price=60.0, price_source="database_daily_prices", dividend_rate=2.4,
        payout_ratio_fraction=0.5, eps_trailing=6.0, earnings_growth=0.05,
        history=make_history(), source="database_snapshot", has_data=True,
    )
    base.update(over)
    return dds.DividendInputs(**base)


def analyze(**over):
    return divs.analyze_inputs(inputs(**over), TODAY)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_dividend_yield_annual_dividend_and_payout_ratio():
    r = analyze()
    assert r.pays_dividend is True
    assert r.annual_dividend == 2.4 and r.annual_dividend_basis == "provider annual dividend rate"
    assert r.dividend_yield_pct == pytest.approx(4.0) and r.dividend_yield_basis == "annual dividend / current price"
    assert r.payout_ratio_pct == pytest.approx(50.0) and r.payout_ratio_basis == "provider payout ratio"


def test_annual_dividend_falls_back_to_trailing_twelve_months_and_payout_to_eps():
    hist = [{"ex_date": d, "amount": 0.6} for d in ("2025-02-15", "2025-05-15", "2025-08-15", "2025-11-15")]
    r = analyze(dividend_rate=None, payout_ratio_fraction=None, history=hist, eps_trailing=4.8)
    assert r.annual_dividend == pytest.approx(2.4)
    assert r.annual_dividend_basis == "sum of regular payments in the last 12 months"
    assert r.payout_ratio_pct == pytest.approx(50.0) and r.payout_ratio_basis == "annual dividend / trailing EPS"


def test_yield_falls_back_to_stored_yield_without_a_price():
    r = analyze(current_price=None, dividend_yield_fraction=0.035)
    assert r.dividend_yield_pct == pytest.approx(3.5) and r.dividend_yield_basis == "stored provider yield"
    assert "current_price" in r.data_availability.missing_fields


def test_dividend_growth_cagr_and_yoy():
    g = analyze().dividend_growth
    assert g.cagr_pct == pytest.approx(5.0, abs=0.01) and g.years_used == 5
    assert (g.start_year, g.end_year) == (2021, 2025)
    assert g.latest_yoy_pct == pytest.approx(5.0, abs=0.01)


def test_consistency_years_and_growth_years():
    c = analyze().consistency
    assert c.history_years_available == 5 and c.consecutive_payment_years == 5
    assert c.years_without_cut == 5 and c.years_of_growth == 4
    assert c.coverage_limited is True  # 20 stored payments = the storage limit


@pytest.mark.parametrize("months,per_year,label,ppy", [
    ((1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), 12, "monthly", 12.0),
    ((2, 5, 8, 11), 4, "quarterly", 4.0),
    ((3, 9), 2, "semi_annual", 2.0),
    ((6,), 1, "annual", 1.0),
])
def test_payment_frequency(months, per_year, label, ppy):
    hist = make_history(2023, 2025, per_year=per_year, months=months)
    f = analyze(history=hist).frequency
    assert f.label == label and f.payments_per_year == pytest.approx(ppy, abs=0.2)
    assert f.last_payment_date == hist[-1]["ex_date"]


def test_special_dividend_is_excluded_from_totals_and_warned():
    hist = make_history(2022, 2025)
    hist.append({"ex_date": "2024-12-20", "amount": 5.0})
    r = analyze(history=hist)
    totals = {t.year: t for t in r.annual_totals}
    assert totals[2024].payments == 4 and totals[2024].total < 3.0
    assert any("special" in w for w in r.warnings)


def test_missing_dividend_history_gives_nulls_not_zeros():
    r = analyze(history=[])
    assert r.pays_dividend is True  # the provider reports an annual dividend rate
    assert r.dividend_growth.cagr_pct is None
    assert r.consistency.history_years_available == 0
    by = {c.name: c for c in r.score.components}
    assert by["growth"].status == "unavailable" and by["consistency"].status == "unavailable"
    assert {"dividend_growth", "dividend_history"} <= set(r.data_availability.missing_fields)
    assert r.calculation_status == "partial" and r.data_availability.status == "partial"
    assert r.score.overall is not None and r.score.coverage_pct < 100  # normalised over what exists


def test_non_payer_has_no_score():
    r = analyze(dividend_rate=None, history=[], payout_ratio_fraction=None)
    assert r.pays_dividend is False and r.calculation_status == "non_payer"
    assert r.score.overall is None and r.rank is None


def test_stock_without_data_is_unavailable():
    r = divs.analyze_inputs(dds.DividendInputs(symbol="ZZZ", messages=["no data"]), TODAY)
    assert r.calculation_status == "unavailable" and r.pays_dividend is None
    assert r.data_availability.status == "unavailable" and "no data" in r.warnings


def test_history_shorter_than_two_years_does_not_produce_growth():
    r = analyze(history=make_history(2025, 2025))
    assert r.dividend_growth.cagr_pct is None


def test_partial_first_year_is_not_used_for_growth():
    hist = make_history(2022, 2025)
    hist = [h for h in hist if not h["ex_date"].startswith(("2022-02", "2022-05"))]  # started mid-2022
    r = analyze(history=hist)
    assert r.dividend_growth.start_year == 2023  # 2022 had only 2 of 4 payments


# ---------------------------------------------------------------------------
# Sustainability, cut risk, scoring
# ---------------------------------------------------------------------------


def test_healthy_dividend_is_strong_low_risk_and_scores_high():
    r = analyze()
    assert r.sustainability.classification == "strong" and r.sustainability.eps_coverage == pytest.approx(2.5)
    assert r.cut_risk.level == "low"
    assert r.score.overall > 80 and r.score.reliability == "high" and r.score.coverage_pct == 100.0
    assert [c.name for c in r.score.components] == ["yield", "payout", "growth", "consistency", "coverage", "cut_risk"]
    assert sum(c.max_points for c in r.score.components) == 100


def test_yield_trap_is_not_rewarded():
    trap = analyze(symbol="TRAP", dividend_rate=9.0, current_price=60.0, payout_ratio_fraction=1.4,
                   eps_trailing=6.4, earnings_growth=-0.3)
    assert trap.dividend_yield_pct == pytest.approx(15.0)
    assert trap.sustainability.classification in ("weak", "at_risk")
    assert trap.cut_risk.level == "high"
    assert trap.score.overall < analyze().score.overall
    assert any("yield" in w.lower() for w in trap.warnings)


def test_negative_earnings_is_at_risk_with_zero_payout_and_coverage_points():
    r = analyze(eps_trailing=-1.0, payout_ratio_fraction=None)
    assert r.sustainability.classification == "at_risk"
    by = {c.name: c for c in r.score.components}
    assert by["payout"].earned == 0 and by["coverage"].earned == 0
    assert r.cut_risk.level in ("moderate", "high")


def test_dividend_cut_is_detected_and_caps_sustainability():
    hist = make_history(2021, 2024, base=1.0, growth=0.0)
    hist += [{"ex_date": f"2025-{m:02d}-15", "amount": 0.5} for m in (2, 5, 8, 11)]
    r = analyze(history=hist, dividend_rate=2.0, payout_ratio_fraction=0.5)
    assert r.consistency.years_without_cut == 1
    assert any("below 2024" in f for f in r.cut_risk.factors)
    assert r.sustainability.classification in ("weak", "at_risk")
    assert r.dividend_growth.cagr_pct < 0
    assert {c.name: c for c in r.score.components}["growth"].earned == 0


def test_overdue_payment_raises_cut_risk():
    hist = make_history(2021, 2025)
    hist = [h for h in hist if h["ex_date"] < "2025-06-01"]  # nothing since May 2025
    r = analyze(history=hist)
    assert any("overdue" in f for f in r.cut_risk.factors)


def test_sustainability_unknown_without_payout_or_eps():
    r = analyze(payout_ratio_fraction=None, eps_trailing=None, earnings_growth=None, history=[])
    assert r.sustainability.classification == "unknown" and r.sustainability.points is None
    assert r.cut_risk.level == "unknown"


def test_scores_are_not_driven_by_yield_alone():
    low_yield_grower = analyze(symbol="LOW", dividend_rate=1.2, current_price=60.0)  # 2 % yield
    high_yield_risky = analyze(symbol="HIGH", dividend_rate=7.0, current_price=60.0,
                               payout_ratio_fraction=1.1, eps_trailing=5.0, earnings_growth=-0.25)
    assert high_yield_risky.dividend_yield_pct > low_yield_grower.dividend_yield_pct
    assert low_yield_grower.score.overall > high_yield_risky.score.overall


# ---------------------------------------------------------------------------
# Universe scan, ranking, failures, filters
# ---------------------------------------------------------------------------


def members(*symbols):
    return [types.SimpleNamespace(symbol=s, name=f"{s} Inc.", sector="Utilities", industry=None)
            for s in symbols]


def test_multiple_stocks_are_screened_and_ranked():
    inp = {
        "AAA": inputs("AAA"),
        "BBB": inputs("BBB", dividend_rate=7.0, payout_ratio_fraction=1.2, eps_trailing=5.0),
        "CCC": inputs("CCC", dividend_rate=None, history=[], payout_ratio_fraction=None),
        "DDD": dds.DividendInputs(symbol="DDD", messages=["no data"]),
    }
    results = divs.scan_universe(members("AAA", "BBB", "CCC", "DDD"), inp, TODAY)
    assert [r.symbol for r in results[:2]] == ["AAA", "BBB"]
    assert results[0].rank == 1 and results[1].rank == 2
    assert {r.symbol: r.rank for r in results if r.rank is None} == {"CCC": None, "DDD": None}
    s = divs.summarize(results)
    assert (s.requested, s.dividend_payers, s.non_payers, s.unavailable) == (4, 2, 1, 1)


def test_individual_stock_failure_does_not_fail_the_scan(monkeypatch):
    real = divs.analyze_inputs

    def flaky(inp, today=None):
        if inp.symbol == "BAD":
            raise RuntimeError("secret-token=abc")
        return real(inp, today)

    monkeypatch.setattr(divs, "analyze_inputs", flaky)
    results = divs.scan_universe(members("AAA", "BAD"), {"AAA": inputs("AAA"), "BAD": inputs("BAD")}, TODAY)
    by = {r.symbol: r for r in results}
    assert by["AAA"].calculation_status == "complete"
    assert by["BAD"].calculation_status == "error" and "abc" not in (by["BAD"].error or "")
    assert divs.summarize(results).error == 1


def test_member_without_loaded_inputs_is_unavailable_not_a_crash():
    results = divs.scan_universe(members("NEW"), {}, TODAY)
    assert results[0].calculation_status == "unavailable"


def _screened():
    inp = {
        "HIGH": inputs("HIGH", dividend_rate=3.6, payout_ratio_fraction=0.9),                        # 6 % yield
        "MID": inputs("MID", dividend_rate=2.4),                                                    # 4 %
        "LOW": inputs("LOW", dividend_rate=1.2, payout_ratio_fraction=0.3, history=make_history(growth=0.0)),  # 2 %, flat
        "NOPAY": inputs("NOPAY", dividend_rate=None, history=[]),
        "NOPO": inputs("NOPO", payout_ratio_fraction=None, eps_trailing=None),
    }
    return divs.scan_universe(members(*inp), inp, TODAY)


def test_filters_min_yield_and_max_payout_and_payers_only():
    res = _screened()
    kept, ex = divs.apply_filters(res, divs.FilterSpec(min_yield=3.0))
    assert {r.symbol for r in kept} == {"HIGH", "MID", "NOPO"} and ex["dividend_payers_only"] == 1
    kept, ex = divs.apply_filters(res, divs.FilterSpec(max_payout_ratio=60))
    assert {r.symbol for r in kept} == {"MID", "LOW"}
    assert ex["max_payout_ratio"] == 2  # HIGH (90 %) and NOPO (unknown payout cannot be verified)
    kept, _ = divs.apply_filters(res, divs.FilterSpec(dividend_payers_only=False))
    assert "NOPAY" in {r.symbol for r in kept}


def test_filters_growth_consistency_sustainability_and_sort():
    res = _screened()
    kept, _ = divs.apply_filters(res, divs.FilterSpec(min_dividend_growth=3.0))
    assert "LOW" not in {r.symbol for r in kept}
    kept, _ = divs.apply_filters(res, divs.FilterSpec(min_consistency_years=5))
    assert {r.symbol for r in kept} == {"HIGH", "MID", "LOW", "NOPO"}
    kept, _ = divs.apply_filters(res, divs.FilterSpec(sustainability=["strong"]))
    assert all(r.sustainability.classification == "strong" for r in kept)
    kept, _ = divs.apply_filters(res, divs.FilterSpec(sort="yield"))
    assert [r.symbol for r in kept][:3] == ["HIGH", "MID", "NOPO"] or kept[0].symbol == "HIGH"
    kept, _ = divs.apply_filters(res, divs.FilterSpec(sort="symbol"))
    assert [r.symbol for r in kept] == sorted(r.symbol for r in kept)


# ---------------------------------------------------------------------------
# Data service (in-memory SQLite) and live fallback
# ---------------------------------------------------------------------------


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


async def _seed(factory, symbols, with_price=True):
    async with factory() as s:
        for sym in symbols:
            s.add(StockFundamentalsSnapshot(**snapshot_kwargs(sym, info=make_info(longName=f"{sym} Corp"))))
            if with_price:
                s.add(DailyPrice(symbol=sym, date=utcnow().date(), open=250, high=252, low=248,
                                 close=250.0, adjusted_close=250.0, volume=1000))
        await s.commit()


@pytest.mark.asyncio
async def test_stored_inputs_are_read_from_the_database_in_batches(session_factory):
    await _seed(session_factory, ["AAA", "BBB"])
    async with session_factory() as db:
        got = await dds.load_stored_inputs(db, members("AAA", "BBB", "CCC"))
    assert set(got) == {"AAA", "BBB"}  # CCC has no snapshot
    a = got["AAA"]
    assert a.source == dds.SOURCE_DB and a.has_data and a.company_name == "AAA Corp"
    assert a.current_price == 250.0 and a.price_source == dds.PRICE_SOURCE_DB
    assert a.dividend_rate == 1.0 and a.payout_ratio_fraction == 0.15 and a.eps_trailing == 6.4
    assert len(a.history) == 3


@pytest.mark.asyncio
async def test_live_fallback_is_used_only_for_missing_symbols_and_is_bounded(session_factory, monkeypatch):
    await _seed(session_factory, ["AAA"])
    live_calls = []

    async def fake_info(symbol):
        live_calls.append(symbol)
        return make_info(longName=f"{symbol} Live") if symbol != "NODATA" else None

    async def fake_divs(symbol):
        idx = pd.to_datetime(["2025-02-10", "2025-05-12"])
        return pd.Series([0.25, 0.25], index=idx)

    monkeypatch.setattr(dds.yfinance_client, "fetch_info", fake_info)
    monkeypatch.setattr(dds.yfinance_client, "fetch_dividends", fake_divs)
    async with session_factory() as db:
        loaded = await dds.load_dividend_inputs(
            db, members("AAA", "LIVE1", "NODATA", "SKIPPED"), live_fallback_max=2)
    assert live_calls == ["LIVE1", "NODATA"]  # AAA came from the database; SKIPPED hit the limit
    assert loaded.live_fallback_count == 2 and loaded.skipped_live_fallback == 1
    assert loaded.inputs["AAA"].source == dds.SOURCE_DB
    assert loaded.inputs["LIVE1"].source == dds.SOURCE_LIVE and loaded.inputs["LIVE1"].has_data
    assert not loaded.inputs["NODATA"].has_data and not loaded.inputs["SKIPPED"].has_data
    assert any("limit" in m for m in loaded.inputs["SKIPPED"].messages)


@pytest.mark.asyncio
async def test_database_outage_degrades_to_bounded_live_data(monkeypatch):
    class Broken:
        async def execute(self, *a, **k):
            raise ConnectionError("db down")

    async def fake_info(symbol):
        return make_info()

    async def fake_divs(symbol):
        return None

    monkeypatch.setattr(dds.yfinance_client, "fetch_info", fake_info)
    monkeypatch.setattr(dds.yfinance_client, "fetch_dividends", fake_divs)
    loaded = await dds.load_dividend_inputs(Broken(), members("AAA"))
    assert loaded.inputs["AAA"].source == dds.SOURCE_LIVE
    assert any("could not be read" in n for n in loaded.notes)


@pytest.mark.asyncio
async def test_live_provider_exception_becomes_unavailable_not_a_failure(monkeypatch):
    async def boom(symbol):
        raise RuntimeError("yahoo down")

    monkeypatch.setattr(dds.yfinance_client, "fetch_info", boom)
    got = await dds.fetch_live_inputs("AAA")
    assert got.has_data is False and got.messages


# ---------------------------------------------------------------------------
# HTTP endpoint
# ---------------------------------------------------------------------------

URL = "/api/scanners/quantitative_set3?scanner=dividend_stock_screener"


class FakeCache:
    def __init__(self, broken=False):
        self.store, self.sets, self.broken = {}, [], broken

    async def get_json(self, key):
        if self.broken:
            raise ConnectionError("redis down")
        return self.store.get(key)

    async def set_json(self, key, value, ttl=None):
        if self.broken:
            raise ConnectionError("redis down")
        self.store[key] = value
        self.sets.append(key)


@pytest.fixture
def client(monkeypatch):
    cache = FakeCache()
    monkeypatch.setattr(cache_service, "cache", cache)
    calls = {"load": 0}
    state = {"members": members("HIGH", "MID", "LOW", "NOPAY", "NOPO")}

    async def get_universe(db, key):
        return state["members"]

    async def load(db, mem, **kw):
        calls["load"] += 1
        inp = {
            "HIGH": inputs("HIGH", dividend_rate=3.6, payout_ratio_fraction=0.9),
            "MID": inputs("MID", dividend_rate=2.4),
            "LOW": inputs("LOW", dividend_rate=1.2, payout_ratio_fraction=0.3, history=make_history(growth=0.0)),
            "NOPAY": inputs("NOPAY", dividend_rate=None, history=[]),
            "NOPO": inputs("NOPO", payout_ratio_fraction=None, eps_trailing=None),
        }
        return dds.LoadedInputs(inp, live_fallback_count=0, skipped_live_fallback=0, notes=[])

    monkeypatch.setattr(scanners_set3.scanner_universe, "get_stock_universe", get_universe)
    monkeypatch.setattr(scanners_set3.dividend_data_service, "load_dividend_inputs", load)

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(scanners_set3.router, prefix="/api")

    async def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    c = TestClient(app, raise_server_exceptions=False)
    c.cache, c.calls, c.state, c.monkeypatch = cache, calls, state, monkeypatch
    return c


def test_endpoint_returns_screened_stocks_with_the_documented_fields(client):
    r = client.get(URL)
    assert r.status_code == 200, r.text
    parsed = ApiResponse[DividendScreenerResponse].model_validate(r.json())
    d = r.json()["data"]
    assert d["scannerId"] == "dividend_stock_screener" and d["category"] == "quantitative"
    assert d["universe"] == "sp500" and d["universeSize"] == 5
    assert {x["symbol"] for x in d["results"]} == {"HIGH", "MID", "LOW", "NOPO"}  # payers only
    first = d["results"][0]
    for field in ("symbol", "companyName", "currentPrice", "dividendYieldPct", "annualDividend",
                  "payoutRatioPct", "dividendGrowth", "history", "sustainability", "cutRisk",
                  "score", "dataAvailability", "warnings", "frequency", "consistency", "rank"):
        assert field in first, field
    assert first["score"]["overall"] is not None
    assert d["methodology"]["version"] == divs.CALCULATION_VERSION
    assert d["pagination"]["total"] == 4 and parsed.data.summary.dividend_payers == 4


def test_endpoint_is_get_only_and_needs_no_body(client):
    assert client.post(URL, json={}).status_code == 405
    assert client.get(URL).status_code == 200


def test_endpoint_filters_via_query_parameters(client):
    d = client.get(URL + "&min_yield=3&max_payout_ratio=80").json()["data"]
    assert [x["symbol"] for x in d["results"]] == ["MID"]
    assert d["filtersApplied"]["minYield"] == 3.0 and d["filtersApplied"]["maxPayoutRatio"] == 80.0
    assert d["filtersApplied"]["excludedBy"]["max_payout_ratio"] >= 2
    d = client.get(URL + "&dividend_payers_only=false").json()["data"]
    assert "NOPAY" in {x["symbol"] for x in d["results"]}
    d = client.get(URL + "&sustainability=strong,adequate&cut_risk=low").json()["data"]
    assert all(x["sustainability"]["classification"] in ("strong", "adequate") for x in d["results"])
    d = client.get(URL + "&min_consistency_years=5&min_dividend_growth=3").json()["data"]
    assert {x["symbol"] for x in d["results"]} == {"HIGH", "MID", "NOPO"}
    d = client.get(URL + "&sector=utilities").json()["data"]
    assert d["pagination"]["total"] == 4
    d = client.get(URL + "&sector=energy").json()["data"]
    assert d["results"] == []


def test_endpoint_sorting_and_pagination(client):
    d = client.get(URL + "&sort=yield&limit=2").json()["data"]
    assert [x["symbol"] for x in d["results"]][0] == "HIGH"
    assert d["pagination"] == {"total": 4, "limit": 2, "offset": 0, "returned": 2, "hasMore": True}
    d2 = client.get(URL + "&sort=yield&limit=2&offset=2").json()["data"]
    assert d2["pagination"]["hasMore"] is False and d2["pagination"]["returned"] == 2
    assert not ({x["symbol"] for x in d["results"]} & {x["symbol"] for x in d2["results"]})


@pytest.mark.parametrize("query", [
    "min_yield=-1", "max_payout_ratio=0", "limit=0", "limit=501", "offset=-1", "sort=bogus",
    "sustainability=amazing", "cut_risk=extreme", "min_consistency_years=-3",
])
def test_endpoint_validation_returns_422_envelope(client, query):
    r = client.get(URL + "&" + query)
    assert r.status_code == 422 and r.json()["success"] is False and r.json()["data"] is None
    assert client.calls["load"] == 0


def test_unknown_universe_is_404_and_empty_universe_is_503(client):
    assert client.get(URL + "&universe=nope").status_code == 404
    client.state["members"] = []
    r = client.get(URL)
    assert r.status_code == 503 and "not been ingested" in r.json()["message"]


def test_scan_is_cached_independently_of_the_filters(client):
    client.get(URL)
    client.get(URL + "&min_yield=3")
    client.get(URL + "&sort=symbol")
    assert client.calls["load"] == 1
    assert client.cache.sets and all(k.startswith("tw:set3:scanner:dividend_universe:SP500:") for k in client.cache.sets)
    assert not any(k.startswith("tw:v") for k in client.cache.sets)
    client.get(URL + "&use_cache=false")
    assert client.calls["load"] == 2


def test_endpoint_survives_redis_failure(client):
    client.monkeypatch.setattr(cache_service, "cache", FakeCache(broken=True))
    assert client.get(URL).status_code == 200


def test_unavailable_stocks_are_reported_not_fatal(client):
    real = scanners_set3.dividend_data_service.load_dividend_inputs

    async def load(db, mem, **kw):
        loaded = await real(db, mem, **kw)
        loaded.inputs["MID"] = dds.DividendInputs(symbol="MID", messages=["provider down"])
        return loaded

    client.monkeypatch.setattr(scanners_set3.dividend_data_service, "load_dividend_inputs", load)
    r = client.get(URL + "&dividend_payers_only=false")
    assert r.status_code == 200
    by = {x["symbol"]: x for x in r.json()["data"]["results"]}
    assert by["MID"]["calculationStatus"] == "unavailable" and by["HIGH"]["score"]["overall"] is not None
    assert "no usable dividend data" in r.json()["message"]
