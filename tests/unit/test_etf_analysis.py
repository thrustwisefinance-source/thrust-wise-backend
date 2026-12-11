"""
Tests for ETF Data Analysis, integrated into the EXISTING ETF details endpoint
GET /api/etfs/{symbol} (no separate /analysis endpoint).

Database, yfinance and Redis are replaced by fakes.
"""

import datetime
import os
import types

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://u:p@localhost:5432/test")
os.environ.setdefault("EODHD_API_TOKEN", "test")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.constants import ETF_REGISTRY  # noqa: E402
from app.database import get_db  # noqa: E402
from app.exceptions import register_exception_handlers  # noqa: E402
from app.routers import etfs  # noqa: E402
from app.schemas.common import ApiResponse  # noqa: E402
from app.schemas.etf_details import EtfDetails  # noqa: E402
from app.services import analytics, etf_analysis  # noqa: E402

TODAY = datetime.datetime.now(datetime.timezone.utc).date()
URL = "/api/etfs/VOO"


def make_prices(years=6.0, base=100.0, seed=3, volume=1_000_000):
    n = int(years * 252)
    rng = np.random.default_rng(seed)
    close = base * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n)))
    dates = pd.bdate_range(end=pd.Timestamp(TODAY), periods=n)
    return [
        types.SimpleNamespace(
            symbol="VOO", date=d.date(), open=float(c), high=float(c) * 1.01, low=float(c) * 0.99,
            close=float(c), adjusted_close=float(c), volume=volume + i,
        )
        for i, (d, c) in enumerate(zip(dates, close, strict=True))
    ]


class FakeCache:
    def __init__(self):
        self.store, self.sets, self.gets = {}, [], []

    async def get_json(self, key):
        self.gets.append(key)
        return self.store.get(key)

    async def set_json(self, key, value, ttl=None):
        self.store[key] = value
        self.sets.append((key, ttl))


def chain_df(kind, oi, vol, strikes=(95, 100, 105)):
    return pd.DataFrame([{"strike": float(k), "bid": 1.0, "ask": 1.1, "lastPrice": 1.05,
                          "volume": vol, "openInterest": oi, "impliedVolatility": 0.2} for k in strikes])


@pytest.fixture
def world(monkeypatch):
    w = types.SimpleNamespace(
        prices=make_prices(), cache=FakeCache(), info={"totalAssets": 500_000_000_000.0,
                                                       "trailingAnnualDividendRate": 6.0},
        expirations=[(TODAY + datetime.timedelta(days=d)).isoformat() for d in (7, 14, 30)],
        calls={}, info_calls=0, db_calls=0,
    )

    async def load_prices(db, symbol, limit=None):
        w.db_calls += 1
        return w.prices

    async def fetch_info(symbol):
        w.info_calls += 1
        return w.info

    async def exps(symbol):
        return w.expirations

    async def chain(symbol, expiration):
        w.calls[expiration] = w.calls.get(expiration, 0) + 1
        return {"calls": chain_df("call", 100, 10), "puts": chain_df("put", 250, 30)}

    monkeypatch.setattr(etfs, "load_prices", load_prices)
    monkeypatch.setattr(etfs, "cache", w.cache)
    monkeypatch.setattr(etf_analysis.yfinance_client, "fetch_info", fetch_info)
    monkeypatch.setattr(etf_analysis.yfinance_client, "fetch_option_expirations", exps)
    monkeypatch.setattr(etf_analysis.yfinance_client, "fetch_option_chain", chain)
    return w


@pytest.fixture
def client(world):
    async def no_db():
        yield None

    app = FastAPI()
    register_exception_handlers(app)
    app.dependency_overrides[get_db] = no_db
    app.include_router(etfs.router, prefix="/api")
    return TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# Stored-price metrics
# ---------------------------------------------------------------------------


def test_52_week_high_and_low_use_the_last_year_of_intraday_extremes(world):
    prices = world.prices
    end = prices[-1].date
    window = [p for p in prices if p.date > end - datetime.timedelta(days=365)]
    m = etf_analysis.compute_stored_metrics(prices)
    assert m["high52_week"].value == round(max(p.high for p in window), 2)
    assert m["low52_week"].value == round(min(p.low for p in window), 2)
    assert m["high52_week"].value >= m["low52_week"].value
    old_high = max(prices, key=lambda p: p.high)  # a spike older than 52 weeks must not count
    spiked = [*prices]
    spiked[10] = types.SimpleNamespace(**{**vars(prices[10]), "high": old_high.high * 10})
    m2 = etf_analysis.compute_stored_metrics(spiked)
    assert m2["high52_week"].value == m["high52_week"].value
    assert m["high52_week"].date <= end.isoformat() and m["high52_week"].status == "available"


def test_short_history_is_reported_not_faked(world):
    tiny = etf_analysis.compute_stored_metrics(make_prices(years=0.4))
    assert tiny["high52_week"].value is not None and "Only" in tiny["high52_week"].note
    assert tiny["average_volume90_day"].status == "available"
    one_month = etf_analysis.compute_stored_metrics(make_prices(years=0.1))
    assert one_month["average_volume90_day"].value is None and one_month["average_volume90_day"].status == "unavailable"


def test_average_volume_windows_and_missing_volume(world):
    m = etf_analysis.compute_stored_metrics(world.prices)
    last30 = [p.volume for p in world.prices[-30:]]
    assert m["average_volume30_day"].value == round(sum(last30) / 30)
    assert m["average_volume90_day"].status == "available" and m["average_volume30_day"].unit == "shares/day"
    nov = make_prices(volume=0)
    for p in nov:
        p.volume = 0
    m = etf_analysis.compute_stored_metrics(nov)
    assert m["average_volume30_day"].value is None and m["average_volume30_day"].status == "unavailable"


def test_static_registry_values_are_labelled_static():
    meta = ETF_REGISTRY["VOO"]
    assert etf_analysis._static_aum(meta).status == "static" and etf_analysis._static_aum(meta).value == meta.aum_usd
    assert etf_analysis._static_yield(meta).value == meta.dividend_yield


# ---------------------------------------------------------------------------
# Live overlay
# ---------------------------------------------------------------------------


def test_live_info_overrides_static_values_when_plausible():
    meta = ETF_REGISTRY["VOO"]
    aum, dy, warns = etf_analysis.apply_live_info(
        {"totalAssets": 5e11, "trailingAnnualDividendRate": 6.0}, 500.0,
        etf_analysis._static_aum(meta), etf_analysis._static_yield(meta), TODAY)
    assert aum.value == 5e11 and aum.status == "available" and aum.source.startswith("yfinance")
    assert dy.value == 1.2 and dy.unit == "%" and dy.status == "available" and warns == []


@pytest.mark.parametrize("info", [{}, None, {"totalAssets": 0, "trailingAnnualDividendRate": -1},
                                  {"totalAssets": "n/a", "trailingAnnualDividendRate": float("nan")}])
def test_unusable_live_info_keeps_the_static_values(info):
    meta = ETF_REGISTRY["VOO"]
    aum, dy, warns = etf_analysis.apply_live_info(
        info, 500.0, etf_analysis._static_aum(meta), etf_analysis._static_yield(meta), TODAY)
    assert aum.status == "static" and dy.status == "static"
    assert (warns != []) == (not info)


def test_implausible_yield_is_rejected():
    meta = ETF_REGISTRY["VOO"]
    _, dy, _ = etf_analysis.apply_live_info(
        {"trailingAnnualDividendRate": 400.0}, 500.0,
        etf_analysis._static_aum(meta), etf_analysis._static_yield(meta), TODAY)  # 80 % -> junk
    assert dy.status == "static"


# ---------------------------------------------------------------------------
# Options metrics
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_options_summary_counts_open_interest_and_volume(world):
    o = await etf_analysis.fetch_options_analysis("VOO", 2, TODAY)
    assert o.status == "available" and len(o.expirations_analyzed) == 2
    first = o.expirations_analyzed[0]
    assert first.call_contracts == 3 and first.put_contracts == 3
    assert first.call_open_interest == 300 and first.put_open_interest == 750
    assert first.put_call_open_interest_ratio == 2.5 and first.put_call_volume_ratio == 3.0
    assert o.total_call_contracts == 6 and o.total_put_open_interest == 1500
    assert o.put_call_open_interest_ratio == 2.5 and o.put_call_volume_ratio == 3.0
    assert o.available_expirations == world.expirations
    assert "not a bullish or bearish sentiment indicator" in o.interpretation_note


@pytest.mark.asyncio
async def test_options_unavailable_variants(world, monkeypatch):
    world.expirations = []
    o = await etf_analysis.fetch_options_analysis("VOO", 1, TODAY)
    assert o.status == "unavailable" and "no listed options" in o.message and o.total_call_contracts is None

    async def none(symbol):
        return None

    monkeypatch.setattr(etf_analysis.yfinance_client, "fetch_option_expirations", none)
    o = await etf_analysis.fetch_options_analysis("VOO", 1, TODAY)
    assert o.status == "unavailable" and "did not respond" in o.message

    async def exps(symbol):
        return [(TODAY + datetime.timedelta(days=5)).isoformat()]

    async def bad_chain(symbol, expiration):
        return None

    monkeypatch.setattr(etf_analysis.yfinance_client, "fetch_option_expirations", exps)
    monkeypatch.setattr(etf_analysis.yfinance_client, "fetch_option_chain", bad_chain)
    o = await etf_analysis.fetch_options_analysis("VOO", 1, TODAY)
    assert o.status == "unavailable" and "could not be retrieved" in o.message


@pytest.mark.asyncio
async def test_zero_call_open_interest_gives_a_null_ratio_not_a_division_error(world, monkeypatch):
    async def chain(symbol, expiration):
        return {"calls": chain_df("call", 0, 0), "puts": chain_df("put", 10, 5)}

    monkeypatch.setattr(etf_analysis.yfinance_client, "fetch_option_chain", chain)
    o = await etf_analysis.fetch_options_analysis("VOO", 1, TODAY)
    assert o.put_call_open_interest_ratio is None and o.put_call_volume_ratio is None
    assert o.total_put_open_interest == 30


# ---------------------------------------------------------------------------
# HTTP contract
# ---------------------------------------------------------------------------


def test_details_endpoint_keeps_every_existing_field_and_adds_the_analysis_fields(client, world):
    r = client.get(URL)
    assert r.status_code == 200, r.text
    ApiResponse[EtfDetails].model_validate(r.json())
    d = r.json()["data"]
    for key in ("symbol", "name", "price", "aum", "dividendYield", "performanceStats", "riskMetrics",
                "holdings", "expenseRatio", "relatedSymbols"):  # the pre-existing contract
        assert key in d, key
    assert set(d["performanceStats"]) >= {"oneYear", "threeYear", "fiveYear"}
    for key in ("high52Week", "low52Week", "averageVolume30Day", "averageVolume90Day"):
        assert d[key]["status"] == "available" and d[key]["value"] is not None, key
    assert d["high52Week"]["date"] and d["high52Week"]["value"] >= d["low52Week"]["value"]
    assert d["aumSource"].startswith("ETF registry") and d["dividendYieldSource"].startswith("ETF registry")
    assert d["options"] is None and d["dataNotes"] == []
    assert d["aum"] == ETF_REGISTRY["VOO"].aum_usd  # unchanged by default
    assert world.info_calls == 0  # the default response needs no network


def test_there_is_no_separate_analysis_endpoint(client):
    routes = {r.path for r in etfs.router.routes}
    assert "/etfs/{symbol}/analysis" not in routes and "/etfs/{symbol}" in routes
    assert client.get("/api/etfs/VOO/analysis").status_code == 404
    assert not any("POST" in r.methods for r in etfs.router.routes)


def test_live_true_overrides_aum_and_yield_with_labelled_provider_values(client, world):
    d = client.get(URL + "?live=true").json()["data"]
    assert d["aum"] == 5e11 and d["aumSource"].startswith("yfinance")
    assert d["dividendYieldSource"].startswith("yfinance") and 0 < d["dividendYield"] < 25
    assert world.info_calls == 1


def test_provider_failure_keeps_the_static_values_and_says_so(client, world):
    world.info = None
    d = client.get(URL + "?live=true").json()["data"]
    assert d["aum"] == ETF_REGISTRY["VOO"].aum_usd and d["aumSource"].startswith("ETF registry")
    assert any("static registry values" in w for w in d["dataNotes"])


def test_options_are_opt_in_on_the_details_endpoint(client, world):
    r = client.get(URL + "?include_options=true&options_expirations=2")
    o = r.json()["data"]["options"]
    assert o["status"] == "available" and len(o["expirationsAnalyzed"]) == 2
    assert o["putCallOpenInterestRatio"] == 2.5 and o["totalCallContracts"] == 6
    assert "interpretationNote" in o


def test_missing_options_are_unavailable_not_an_error(client, world):
    world.expirations = []
    r = client.get(URL + "?include_options=true")
    assert r.status_code == 200 and r.json()["data"]["options"]["status"] == "unavailable"
    assert r.json()["data"]["price"] > 0


def test_short_history_gives_null_returns_unchanged_and_available_52w(client, world):
    world.prices = make_prices(years=0.5)
    d = client.get(URL).json()["data"]
    assert d["high52Week"]["status"] == "available" and d["averageVolume90Day"]["status"] == "available"


def test_caching_default_and_extended_variants(client, world):
    client.get(URL)
    client.get(URL)
    assert len(world.cache.sets) == 1 and world.cache.sets[0][0] == "tw:v1:details:VOO" and world.cache.sets[0][1] is None
    client.get(URL + "?live=true")
    client.get(URL + "?live=true")
    assert world.info_calls == 1 and len(world.cache.sets) == 2
    assert world.cache.sets[1][1] == 900 and world.cache.sets[1][0].startswith("tw:v1:details:VOO:x:")
    client.get(URL + "?include_options=true")
    assert len(world.cache.sets) == 3  # a different key; the cheaper payload is not reused


def test_errors(client, world):
    assert client.get("/api/etfs/NOPE").status_code == 404
    world.prices = []
    r = client.get(URL)
    assert r.status_code == 503 and "not been ingested" in r.text
    world.prices = make_prices()
    assert client.get(URL + "?options_expirations=0").status_code == 422
    assert client.get(URL + "?options_expirations=9").status_code == 422
    assert client.post(URL).status_code == 405
