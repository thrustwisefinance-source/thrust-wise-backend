"""
Technical Set 3 scanners:

    GET /api/scanners/technical_set3?scanner=daily_price_momentum|moving_average_crossover

Pure calculation tests plus endpoint tests with a faked universe / price loader (no network,
database or Redis).
"""

import os

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://u:p@localhost:5432/test")
os.environ.setdefault("EODHD_API_TOKEN", "test")

from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.database import get_db  # noqa: E402
from app.exceptions import register_exception_handlers  # noqa: E402
from app.routers import scanners_set3  # noqa: E402
from app.scanners.set_3_scanners.services import cache_service  # noqa: E402
from app.scanners.set_3_scanners.technical import technical_scanners as tech  # noqa: E402

N = 260
IDX = pd.bdate_range(end=pd.Timestamp("2026-12-24"), periods=N)


def flat(level=100.0, last=None):
    v = np.full(N, level)
    if last is not None:
        v[-1] = last
    return pd.Series(v, index=IDX)


def down_then_up(cross_ago):
    """Declining prices, then a sharp rise starting ``cross_ago`` bars before the end so the fast
    MA crosses above the slow MA near the end."""
    v = np.linspace(200, 100, N)
    v[N - cross_ago:] = np.linspace(100, 400, cross_ago)
    return pd.Series(v, index=IDX)


def up_then_down(cross_ago):
    return pd.Series(np.max(down_then_up(cross_ago)) * 2 - down_then_up(cross_ago).to_numpy(), index=IDX)


META = {s: (f"{s} Inc", "Technology") for s in ("UP", "DOWN", "FLAT", "SHORT", "OLD")}


# ---------------------------------------------------------------- momentum
def test_momentum_classifies_with_configurable_thresholds():
    data = {"UP": flat(100, 103), "DOWN": flat(100, 96), "FLAT": flat(100, 100.5)}
    out = tech.scan_daily_price_momentum(
        data, META, lookback_days=1, positive_threshold_pct=2, negative_threshold_pct=3
    )
    got = {r.symbol: r for r in out.rows}
    assert set(got) == {"UP", "DOWN"}
    assert got["UP"].classification == "positive" and got["UP"].change_pct == pytest.approx(3.0)
    assert got["DOWN"].classification == "negative" and got["DOWN"].change_pct == pytest.approx(-4.0)
    assert got["UP"].price == 103 and got["UP"].previous_price == 100
    # tighter negative threshold still excludes -4 when the bar is 5
    out = tech.scan_daily_price_momentum(
        data, META, lookback_days=1, positive_threshold_pct=2, negative_threshold_pct=5
    )
    assert {r.symbol for r in out.rows} == {"UP"}
    assert out.summary.positive == 1 and out.summary.negative == 0 and out.summary.evaluated == 3


def test_momentum_lookback_and_negative_sign_tolerance():
    s = flat(100)
    s.iloc[-6:] = [100, 101, 102, 103, 104, 105]
    out = tech.scan_daily_price_momentum(
        {"UP": s}, META, lookback_days=5, positive_threshold_pct=5, negative_threshold_pct=-5
    )
    assert out.rows[0].change_pct == pytest.approx(5.0)
    assert out.rows[0].previous_price_date == s.index[-6].date().isoformat()


def test_momentum_isolates_short_and_stale_series():
    data = {"UP": flat(100, 105), "SHORT": flat(100).iloc[-1:], "OLD": flat(100, 90).iloc[:-30]}
    out = tech.scan_daily_price_momentum(
        data, META, lookback_days=1, positive_threshold_pct=2, negative_threshold_pct=2
    )
    assert [r.symbol for r in out.rows] == ["UP"]
    assert out.summary.insufficient_history == 1 and out.summary.stale == 1
    assert out.summary.universe_size == 3


# ---------------------------------------------------------------- crossover
def test_bullish_crossover_detected_with_lookback():
    s = down_then_up(30)
    hit = None
    for ago in range(1, 40):
        hit = tech.detect_crossover(s.iloc[: N - ago + 1] if ago > 1 else s, 20, 50, "sma", 1)
        if hit:
            break
    assert hit and hit["signal"] == "bullish"
    # the crossover is seen by a wide-enough lookback from the final bar
    wide = tech.detect_crossover(s, 20, 50, "sma", 40)
    assert wide and wide["signal"] == "bullish" and wide["index"] <= N - 1


def test_scan_returns_bullish_and_bearish_and_filters_by_signal():
    bull, bear = down_then_up(30), up_then_down(30)
    data = {"UP": bull, "DOWN": bear, "FLAT": flat()}
    out = tech.scan_moving_average_crossover(
        data, META, fast_period=20, slow_period=50, crossover_lookback_bars=40
    )
    got = {r.symbol: r for r in out.rows}
    assert got["UP"].signal == "bullish" and got["DOWN"].signal == "bearish"
    assert "FLAT" not in got
    assert got["UP"].fast_ma > got["UP"].slow_ma and got["DOWN"].fast_ma < got["DOWN"].slow_ma
    assert got["UP"].fast_period == 20 and got["UP"].slow_period == 50
    assert out.summary.bullish == 1 and out.summary.bearish == 1
    only = tech.scan_moving_average_crossover(
        data, META, fast_period=20, slow_period=50, crossover_lookback_bars=40, signal="bearish"
    )
    assert [r.symbol for r in only.rows] == ["DOWN"]


def test_crossover_reuses_the_strategy_moving_average():
    from app.strategies.set_3_strategies import technical as t

    assert tech._moving_average is t._moving_average


def test_ema_crossover_runs_and_needs_history():
    out = tech.scan_moving_average_crossover(
        {"UP": down_then_up(30), "SHORT": flat().iloc[-40:]}, META,
        fast_period=10, slow_period=30, ma_type="ema", crossover_lookback_bars=40,
    )
    assert out.summary.insufficient_history == 1
    assert out.rows and out.rows[0].ma_type == "ema"


# ---------------------------------------------------------------- endpoint
@pytest.fixture
def env(monkeypatch):
    store: dict = {}
    calls = {"load": 0}
    state = {"series": {"UP": flat(100, 104), "DOWN": flat(100, 95), "FLAT": flat(100, 100.2)}}

    async def get_universe(db, key):
        return [
            SimpleNamespace(symbol=s, name=f"{s} Inc", sector="Technology" if s != "DOWN" else "Energy",
                            industry="X")
            for s in state["series"]
        ]

    async def load(db, symbols, days):
        calls["load"] += 1
        return state["series"]

    async def get_cached(key):
        return store.get(key)

    async def set_cached(key, value, ttl):
        store[key] = value

    monkeypatch.setattr(scanners_set3.scanner_universe, "get_stock_universe", get_universe)
    monkeypatch.setattr(scanners_set3, "_load_close_series", load)
    monkeypatch.setattr(cache_service, "get_cached", get_cached)
    monkeypatch.setattr(cache_service, "set_cached", set_cached)
    scanners_set3._scan_locks.clear()

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(scanners_set3.router, prefix="/api")

    async def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    client = TestClient(app, raise_server_exceptions=False)
    client.calls, client.state = calls, state
    return client


URL = "/api/scanners/technical_set3"


def test_endpoint_momentum_returns_all_matches_in_one_response(env):
    r = env.get(URL + "?scanner=daily_price_momentum&positive_threshold_pct=2&negative_threshold_pct=2")
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["scanner"] == "daily_price_momentum" and data["universe"] == "sp500"
    syms = {x["symbol"]: x for x in data["results"]}
    assert set(syms) == {"UP", "DOWN"}
    row = syms["UP"]
    for f in ("symbol", "companyName", "price", "changePct", "classification", "previousPrice", "lookbackDays"):
        assert f in row, f
    assert row["classification"] == "positive" and syms["DOWN"]["classification"] == "negative"
    assert data["pagination"]["total"] == 2 and data["pagination"]["hasMore"] is False
    assert data["summary"]["universeSize"] == 3 and data["summary"]["positive"] == 1


def test_endpoint_filters_sort_and_cache(env):
    r = env.get(URL + "?classification=negative")
    assert [x["symbol"] for x in r.json()["data"]["results"]] == ["DOWN"]
    r = env.get(URL + "?sector=Energy")
    assert [x["symbol"] for x in r.json()["data"]["results"]] == ["DOWN"]
    r = env.get(URL + "?sort=change_pct_asc")
    assert [x["symbol"] for x in r.json()["data"]["results"]] == ["DOWN", "UP"]
    assert env.calls["load"] == 1  # one universe scan, later calls served from the cache
    assert env.get(URL + "?sort=bogus").status_code == 422


def test_endpoint_crossover(env):
    env.state["series"] = {"UP": down_then_up(30), "DOWN": up_then_down(30), "FLAT": flat()}
    q = "?scanner=moving_average_crossover&fast_period=20&slow_period=50&crossover_lookback_bars=40"
    r = env.get(URL + q)
    assert r.status_code == 200, r.text
    res = {x["symbol"]: x for x in r.json()["data"]["results"]}
    assert res["UP"]["signal"] == "bullish" and res["DOWN"]["signal"] == "bearish"
    for f in ("fastMa", "slowMa", "crossoverDate", "barsSinceCrossover", "spreadPct"):
        assert f in res["UP"], f
    r = env.get(URL + q + "&signal=bullish")
    assert [x["symbol"] for x in r.json()["data"]["results"]] == ["UP"]
    assert env.get(URL + "?scanner=moving_average_crossover&fast_period=60&slow_period=20").status_code == 422


def test_unknown_universe_and_empty_prices(env):
    assert env.get(URL + "?universe=nope").status_code == 404
    env.state["series"] = {"UP": flat().iloc[:0], "DOWN": flat().iloc[:0]}  # members, no stored prices
    r = env.get(URL + "?use_cache=false")
    assert r.status_code == 200 and r.json()["data"]["results"] == []
    assert r.json()["data"]["summary"]["insufficientHistory"] == 2
    assert "No price history" in r.json()["message"]


def test_missing_stored_prices_are_filled_from_the_provider(env, monkeypatch):
    from app.scanners import price_fill

    recent = pd.bdate_range(end=pd.Timestamp.now().normalize() - pd.Timedelta(days=1), periods=5)
    env.state["series"] = {"UP": flat().iloc[:0], "DOWN": flat().iloc[:0]}  # members, nothing stored
    asked: list = []

    def download(symbols, start, end):
        asked.extend(symbols)
        return {"UP": pd.Series([100, 100, 100, 100, 110.0], index=recent)}  # DOWN: provider has nothing

    monkeypatch.setattr(price_fill, "_download_blocking", download)
    monkeypatch.setattr(scanners_set3, "_load_close_series", _nothing_stored)
    r = env.get(URL + "?use_cache=false")
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert sorted(asked) == ["DOWN", "UP"]
    assert [x["symbol"] for x in data["results"]] == ["UP"]
    assert data["summary"]["evaluated"] == 1 and data["summary"]["insufficientHistory"] == 1
    assert any("fetched live" in n for n in data["notes"])


async def _nothing_stored(db, symbols, days):
    return {}
