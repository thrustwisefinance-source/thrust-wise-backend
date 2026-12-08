"""
Tests for the complete-details rows of GET /api/scanners/stocks.

Real router + real SQL against in-memory SQLite. Yahoo is never contacted:
sockets are blocked and the refresh function is replaced by a recording fake.
"""

import asyncio
import datetime
import socket

import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.exceptions import register_exception_handlers
from app.models import StockFundamentalsSnapshot, StockUniverseMember
from app.routers import scanners
from app.scanners import data as scanner_data
from app.scanners import stock_details_service as svc
from app.schemas import (
    ApiResponse,
    StockDetailsResponse,
    StockListItem,
    StockListResponse,
)
from tests.unit.test_stock_details import price_rows, snapshot_kwargs, utcnow

LISTING_KEYS = {"symbol", "name", "sector", "industry", "exchange"}
ENVELOPE_KEYS = {
    "universe", "universeLabel", "totalStocks", "limit", "offset", "hasNext", "hasPrevious", "stocks",
}  # fmt: skip


@pytest_asyncio.fixture
async def db_env():
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine.sync_engine, "connect")
    def _now(dbapi_conn, _):
        dbapi_conn.create_function("now", 0, lambda: "2026-01-01 00:00:00")

    # Older SQLAlchemy (the pinned 2.0.30) emits `DEFAULT now()`, which SQLite rejects.
    @event.listens_for(engine.sync_engine, "before_cursor_execute", retval=True)
    def _ddl(conn, cursor, statement, parameters, context, executemany):
        return statement.replace("DEFAULT now()", "DEFAULT (now())"), parameters

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    svc._inflight.clear()
    svc._last_attempt.clear()
    svc._queue.clear()
    svc._workers.clear()
    yield engine, async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
def refreshed(monkeypatch):
    """Symbols handed to the (fake) provider refresh."""
    calls = []

    async def fake(symbol):
        calls.append(symbol)
        return True

    monkeypatch.setattr(scanner_data, "refresh_single_symbol", fake)
    return calls


@pytest.fixture
def client(db_env, monkeypatch):
    _, factory = db_env
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(scanners.router, prefix="/api")

    async def _db():
        async with factory() as s:
            yield s

    app.dependency_overrides[get_db] = _db

    def _blocked(*a, **k):
        raise AssertionError("network access attempted")

    with TestClient(app) as c:
        monkeypatch.setattr(socket.socket, "connect", _blocked)
        yield c


def member(symbol, sector="Information Technology", name=None):
    return StockUniverseMember(
        universe="sp500", symbol=symbol, name=name or f"{symbol} Inc.", sector=sector,
        industry="Industry", exchange="US", is_current=True,
    )  # fmt: skip


async def seed(db_env, members, snapshots=(), prices=()):
    _, factory = db_env
    async with factory() as s:
        s.add_all(members)
        s.add_all(StockFundamentalsSnapshot(**kw) for kw in snapshots)
        for group in prices:
            s.add_all(group)
        await s.commit()


async def seed_full(db_env, symbols):
    await seed(
        db_env,
        [member(s) for s in symbols],
        [snapshot_kwargs(s) for s in symbols],
        [price_rows(s, start_price=100.0 + i) for i, s in enumerate(symbols)],
    )


def listing(client, **params):
    r = client.get("/api/scanners/stocks", params=params)
    assert r.status_code == 200, r.text
    return r.json()["data"]


@pytest.mark.asyncio
async def test_rows_carry_complete_details_identical_to_the_single_endpoint(
    client, db_env, refreshed
):
    await seed_full(db_env, ["AAA", "BBB"])
    data = listing(client)
    assert set(data) == ENVELOPE_KEYS
    for index, row in enumerate(data["stocks"]):
        single = client.get(f"/api/scanners/stocks/{row['symbol']}").json()["data"]
        assert {
            k: v for k, v in row.items() if k not in LISTING_KEYS - {"symbol"}
        } == single
        # prices are grouped per symbol, never mixed
        assert (
            row["marketData"]["currentPrice"]
            == price_rows(row["symbol"], start_price=100.0 + index)[-1].close
        )
        assert (
            row["dividends"]["dividendHistory"]
            and row["financialInformation"]["revenue"] == 4.0e11
        )
        # flat fields stay as stored in the universe table; the profile prefers the provider
        assert (row["sector"], row["exchange"]) == ("Information Technology", "US")
        assert row["companyProfile"]["sector"] == "Technology"
    assert refreshed == []


@pytest.mark.asyncio
async def test_pagination_and_filters_apply_to_detailed_rows(
    client, db_env, refreshed, monkeypatch
):
    monkeypatch.setattr(svc.settings, "stock_details_on_demand_refresh", False)
    symbols = [f"S{i:02d}" for i in range(30)]
    await seed(
        db_env,
        [
            member(s, "Financials" if i % 3 == 0 else "Energy")
            for i, s in enumerate(symbols)
        ],
    )
    first, second = listing(client), listing(client, offset=25)
    assert [r["symbol"] for r in first["stocks"] + second["stocks"]] == symbols
    assert (first["limit"], first["hasNext"], first["hasPrevious"]) == (25, True, False)
    assert (second["totalStocks"], second["hasNext"], second["hasPrevious"]) == (
        30,
        False,
        True,
    )
    filtered = listing(client, sector="financials", limit=4)
    assert (filtered["totalStocks"], len(filtered["stocks"]), filtered["hasNext"]) == (
        10,
        4,
        True,
    )
    searched = listing(client, search="s0", sector="Financials")
    assert [r["symbol"] for r in searched["stocks"]] == ["S00", "S03", "S06", "S09"]
    assert searched["totalStocks"] == 4 and "marketData" in searched["stocks"][0]


@pytest.mark.asyncio
async def test_missing_fundamentals_are_null_and_explained(
    client, db_env, refreshed, monkeypatch
):
    monkeypatch.setattr(svc.settings, "stock_details_on_demand_refresh", False)
    await seed(db_env, [member("AAA")], prices=[price_rows("AAA")])
    row = listing(client)["stocks"][0]
    assert (
        row["valuationMetrics"]["forwardPe"] is None
        and row["financialInformation"]["revenue"] is None
    )
    assert (
        row["ownership"]["institutionalOwnership"] is None
        and row["dividends"]["paysDividend"] is None
    )
    assert row["marketData"]["currentPrice"] is not None and row["lastUpdated"] is None
    availability = row["dataAvailability"]
    assert availability["fundamentalsSnapshotAvailable"] is False
    assert availability["sections"]["valuationMetrics"]["status"] == "unavailable"
    assert (
        row["freshness"]["isStale"] is True
        and row["freshness"]["refreshStatus"] == "disabled"
    )


@pytest.mark.asyncio
async def test_missing_price_history(client, db_env, refreshed):
    await seed(db_env, [member("AAA"), member("BBB")], [snapshot_kwargs("AAA")])
    with_snapshot, with_nothing = listing(client)["stocks"]
    assert with_snapshot["marketData"]["priceSource"] == "provider_snapshot"
    assert with_snapshot["dataAvailability"]["priceHistoryAvailable"] is False
    assert with_nothing["marketData"]["currentPrice"] is None
    assert with_nothing["marketData"]["priceSource"] is None
    assert with_nothing["dataAvailability"]["overall"] == "unavailable"


@pytest.mark.asyncio
async def test_query_count_does_not_grow_with_page_size(client, db_env, refreshed):
    engine, _ = db_env
    await seed_full(db_env, [f"S{i:02d}" for i in range(20)])
    statements = []

    def record(conn, cursor, statement, *args):
        statements.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", record)
    for limit in (1, 5, 20):
        statements.clear()
        assert len(listing(client, limit=limit)["stocks"]) == limit
        assert len(statements) == 4, statements  # count, page, snapshots, prices


@pytest.mark.asyncio
async def test_response_never_waits_and_background_refreshes_are_bounded(
    db_env, monkeypatch
):
    _, factory = db_env
    monkeypatch.setattr(svc.settings, "stock_list_refresh_concurrency", 2)
    monkeypatch.setattr(svc.settings, "stock_list_refresh_max_pending", 5)
    gate = asyncio.Event()
    calls, running, peak = [], 0, 0

    async def slow(symbol):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        calls.append(symbol)
        await gate.wait()
        running -= 1
        return True

    monkeypatch.setattr(scanner_data, "refresh_single_symbol", slow)
    members = [member(f"S{i:02d}") for i in range(12)]
    async with factory() as db:
        first = await asyncio.wait_for(
            svc.get_stock_details_bulk(db, "sp500", members), timeout=2
        )
        await asyncio.sleep(0.01)
        again = await asyncio.wait_for(
            svc.get_stock_details_bulk(db, "sp500", members), timeout=2
        )
    statuses = [d.freshness.refresh_status for d in first]
    assert statuses == ["refresh_scheduled"] * 5 + ["deferred"] * 7
    assert calls == ["S00", "S01"]  # only two in flight, the other three wait
    # the two running ones freed two queue slots; nothing is queued twice
    assert [d.freshness.refresh_status for d in again].count("refresh_scheduled") == 7
    gate.set()
    await asyncio.gather(*svc._workers)
    assert sorted(calls) == [f"S{i:02d}" for i in range(7)] and peak == 2


@pytest.mark.asyncio
async def test_repeated_requests_do_not_call_the_provider_again(db_env, refreshed):
    _, factory = db_env
    old = utcnow() - datetime.timedelta(hours=100)
    members = [member("FRESH"), member("STALE")]
    await seed(
        db_env,
        members,
        [snapshot_kwargs("FRESH"), snapshot_kwargs("STALE", fetched_at=old)],
    )
    async with factory() as db:
        first = await svc.get_stock_details_bulk(db, "sp500", members)
        await asyncio.gather(*svc._workers)
        second = await svc.get_stock_details_bulk(db, "sp500", members)
    assert [d.freshness.refresh_status for d in first] == [
        "not_needed",
        "refresh_scheduled",
    ]
    assert [d.freshness.refresh_status for d in second] == ["not_needed", "cooldown"]
    assert refreshed == ["STALE"]


@pytest.mark.asyncio
async def test_json_matches_the_response_schema(client, db_env, refreshed):
    await seed_full(db_env, ["AAA"])
    body = client.get("/api/scanners/stocks").json()
    parsed = ApiResponse[StockListResponse].model_validate(body)
    assert (
        parsed.model_dump(mode="json", by_alias=True) == body
    )  # nothing dropped or added
    row = body["data"]["stocks"][0]
    assert set(row) == {f.alias for f in StockListItem.model_fields.values()}
    assert {
        f.alias for f in StockDetailsResponse.model_fields.values()
    } | LISTING_KEYS == set(row)
    schemas = client.app.openapi()["components"]["schemas"]
    assert set(schemas["StockListItem"]["properties"]) == set(row)


@pytest.mark.asyncio
async def test_canslim_scanner_still_works(client, db_env, refreshed, monkeypatch):
    async def no_cache(key, compute):
        return await compute()

    monkeypatch.setattr(scanners.cache, "get_or_compute", no_cache)
    await seed_full(db_env, ["AAA", "BBB"])
    r = client.get("/api/scanners/canslim")
    assert r.status_code == 200, r.text
    assert {x["symbol"] for x in r.json()["data"]["results"]} == {"AAA", "BBB"}
    assert refreshed == []
