"""
Tests for GET /api/scanners/stocks (shared stock-universe listing).

Runs the real router + real SQL against an in-memory SQLite database
seeded with a synthetic 503-row "sp500" universe (plus stale and other-
universe rows). Network access is blocked for the duration of each test,
proving the endpoint makes no external (yfinance/EODHD) calls.
"""

import socket

import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.exceptions import register_exception_handlers
from app.models import StockUniverseMember
from app.routers import scanners
from app.scanners import stock_details_service

N_ACTIVE = 503
SECTORS = ["Information Technology", "Health Care", "Financials"]


@pytest_asyncio.fixture
async def session_factory():
    engine = create_async_engine(
        "sqlite+aiosqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )

    @event.listens_for(engine.sync_engine, "connect")
    def _sqlite_now(dbapi_conn, _):  # models use server_default now() (Postgres)
        dbapi_conn.create_function("now", 0, lambda: "2026-01-01 00:00:00")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as s:
        rows = [
            StockUniverseMember(
                universe="sp500",
                symbol=f"T{i:03d}",
                name=f"Company {i:03d} Inc.",
                sector=SECTORS[i % 3],
                industry="Industry",
                exchange="US",
                is_current=True,
            )
            for i in range(N_ACTIVE - 2)
        ]
        rows += [
            StockUniverseMember(universe="sp500", symbol="AAPL", name="Apple Inc.",
                                sector="Information Technology", industry="Technology Hardware",
                                exchange="US", is_current=True),
            StockUniverseMember(universe="sp500", symbol="A_B", name="100% Under_score Corp",
                                sector=None, industry=None, exchange="US", is_current=True),
            # stale (dropped from index) and a different universe: must never appear
            StockUniverseMember(universe="sp500", symbol="OLD", name="Old Co", sector="Financials",
                                exchange="US", is_current=False),
            StockUniverseMember(universe="nasdaq100", symbol="NDQ", name="Nasdaq Co", exchange="US",
                                is_current=True),
        ]
        s.add_all(rows)
        await s.commit()
    yield factory
    await engine.dispose()


@pytest.fixture
def client(session_factory, monkeypatch):
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(scanners.router, prefix="/api")

    async def _db():
        async with session_factory() as s:
            yield s

    app.dependency_overrides[get_db] = _db
    # these tests cover paging/filtering; refresh scheduling is tested in test_scanner_stocks_details
    monkeypatch.setattr(stock_details_service.settings, "stock_details_on_demand_refresh", False)

    def _blocked(*a, **k):
        raise AssertionError("network access attempted")

    with TestClient(app) as c:
        monkeypatch.setattr(socket.socket, "connect", _blocked)
        yield c


def get(client, **params):
    return client.get("/api/scanners/stocks", params=params)


@pytest.mark.asyncio
async def test_db_count_matches_total(client, session_factory):
    async with session_factory() as s:
        db_count = await s.scalar(
            select(func.count()).select_from(StockUniverseMember).where(
                StockUniverseMember.universe == "sp500", StockUniverseMember.is_current.is_(True)
            )
        )
    assert db_count == N_ACTIVE
    d = get(client, universe="sp500", limit=500).json()["data"]
    assert d["totalStocks"] == db_count


def test_default_first_page(client):
    r = get(client)
    assert r.status_code == 200
    d = r.json()["data"]
    assert (d["universe"], d["universeLabel"]) == ("sp500", "S&P 500")
    assert (d["limit"], d["offset"]) == (25, 0)
    assert len(d["stocks"]) == 25
    assert d["hasNext"] is True and d["hasPrevious"] is False
    assert {"symbol", "name", "sector", "industry", "exchange", "marketData"} <= set(d["stocks"][0])
    syms = [s["symbol"] for s in d["stocks"]]
    assert syms == sorted(syms)
    assert "OLD" not in syms and "NDQ" not in syms


def test_limit_500_returns_all_in_two_pages(client):
    d = get(client, limit=500).json()["data"]
    assert len(d["stocks"]) == 500 and d["hasNext"] is True
    d2 = get(client, limit=500, offset=500).json()["data"]
    assert len(d2["stocks"]) == N_ACTIVE - 500
    assert d2["hasNext"] is False and d2["hasPrevious"] is True
    all_syms = [s["symbol"] for s in d["stocks"] + d2["stocks"]]
    assert len(set(all_syms)) == N_ACTIVE


def test_offset_pagination_is_contiguous(client):
    p1 = get(client, limit=10, offset=0).json()["data"]["stocks"]
    p2 = get(client, limit=10, offset=10).json()["data"]["stocks"]
    full = get(client, limit=20, offset=0).json()["data"]["stocks"]
    assert p1 + p2 == full


def test_offset_past_end_is_empty_not_error(client):
    d = get(client, offset=10000).json()["data"]
    assert d["stocks"] == [] and d["totalStocks"] == N_ACTIVE
    assert d["hasNext"] is False and d["hasPrevious"] is True


def test_search_by_symbol_and_name_case_insensitive(client):
    d = get(client, search="aapl").json()["data"]
    assert [s["symbol"] for s in d["stocks"]] == ["AAPL"] and d["totalStocks"] == 1
    d = get(client, search="Apple").json()["data"]
    assert [s["symbol"] for s in d["stocks"]] == ["AAPL"]


def test_search_wildcards_are_literal(client):
    d = get(client, search="%").json()["data"]
    assert [s["symbol"] for s in d["stocks"]] == ["A_B"]
    d = get(client, search="_").json()["data"]
    assert [s["symbol"] for s in d["stocks"]] == ["A_B"]


def test_sector_filter_and_total_respects_filter(client):
    d = get(client, sector="information technology", limit=500).json()["data"]
    assert d["totalStocks"] == len(d["stocks"]) > 0
    assert {s["sector"] for s in d["stocks"]} == {"Information Technology"}
    d = get(client, sector="Information Technology", search="Apple").json()["data"]
    assert d["totalStocks"] == 1


def test_empty_search_result_is_graceful(client):
    r = get(client, search="zzzzzz")
    assert r.status_code == 200
    body = r.json()
    assert body["data"]["stocks"] == [] and body["data"]["totalStocks"] == 0
    assert body["data"]["hasNext"] is False and body["message"]


def test_registered_but_not_ingested_universe_is_empty(client):
    r = get(client, universe="russell1000")
    assert r.status_code == 200
    assert r.json()["data"]["stocks"] == [] and "not been ingested" in r.json()["message"]


@pytest.mark.parametrize(
    "params,status",
    [
        ({"universe": "dow30"}, 404),
        ({"offset": -1}, 422),
        ({"limit": 501}, 422),
        ({"limit": 0}, 422),
    ],
)
def test_invalid_parameters(client, params, status):
    r = get(client, **params)
    assert r.status_code == status
    assert r.json()["success"] is False


def test_nullable_fields_returned_as_null(client):
    d = get(client, search="A_B").json()["data"]["stocks"][0]
    assert d["sector"] is None and d["industry"] is None
