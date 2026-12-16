"""
Tests for the Set 3 technical strategy ``moving_average_cross``:

    GET /api/etfs/{symbol}/strategies/technical_set3?strategies=moving_average_cross
        &short_period=60&long_period=200

The calculation is checked against an independent plain-Python reference; the endpoint is
mounted on a throwaway FastAPI app with the database / Redis replaced by fakes.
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
from pydantic import ValidationError  # noqa: E402

from app.database import get_db  # noqa: E402
from app.exceptions import register_exception_handlers  # noqa: E402
from app.routers import strategy_set3 as registry_router  # noqa: E402
from app.schemas.common import ApiResponse  # noqa: E402
from app.schemas.strategy_set3 import (  # noqa: E402
    MA_CROSS_ID,
    MaCrossParams,
    MaCrossResult,
    TechnicalSet3Response,
)
from app.strategies.set_3_strategies import CATEGORY_REGISTRIES, technical  # noqa: E402
from app.strategies.set_3_strategies.common import (  # noqa: E402
    Set3Context,
    Set3StrategyUnavailable,
    prices_to_frame,
)

ET = datetime.timezone(datetime.timedelta(hours=-5))


def rows_for(prices, start=datetime.date(2022, 1, 3)):
    dates = pd.bdate_range(start, periods=len(prices))
    return [types.SimpleNamespace(date=d.date(), close=float(p), adjusted_close=float(p), volume=1000)
            for d, p in zip(dates, prices)]


def run(prices, short=10, long=40, ma_type="sma", **extra):
    params = MaCrossParams(short_period=short, long_period=long, ma_type=ma_type, **extra)
    ctx = Set3Context(symbol="VOO", prices=prices_to_frame(rows_for(prices)), params=params)
    return technical.compute_moving_average_cross(ctx)


def wave(n=400, amp=10.0, period=15.0, drift=0.05):
    i = np.arange(n)
    return 100 + amp * np.sin(i / period) + drift * i


def ref_crossovers(prices, s, l):
    """Independent reference: walk the bars, remember the last strict ordering."""
    out, state = [], None
    for i in range(l - 1, len(prices)):
        d = np.mean(prices[i - s + 1: i + 1]) - np.mean(prices[i - l + 1: i + 1])
        if d == 0:
            continue
        new = 1 if d > 0 else -1
        if state is not None and new != state:
            out.append((i, "bullish" if new == 1 else "bearish"))
        state = new
    return out


@pytest.fixture(autouse=True)
def after_close(monkeypatch):
    """Pin the clock to a Saturday so no bar is 'today' and the session is not open."""
    monkeypatch.setattr(technical, "_now_et", lambda: datetime.datetime(2030, 1, 5, 12, 0, tzinfo=ET))


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def test_registered_in_the_technical_set3_registry_only():
    assert MA_CROSS_ID in CATEGORY_REGISTRIES["technical"]
    for category in ("quantitative", "regime", "calendar", "portfolio"):
        assert MA_CROSS_ID not in CATEGORY_REGISTRIES[category]
    spec = CATEGORY_REGISTRIES["technical"][MA_CROSS_ID]
    assert spec.category == "technical" and spec.title == "Moving Average Cross"


def test_default_parameters_are_60_and_200():
    p = MaCrossParams()
    assert (p.short_period, p.long_period, p.ma_type) == (60, 200, "sma")


@pytest.mark.parametrize("short,long", [(50, 50), (200, 60)])
def test_short_period_must_be_smaller_than_long_period(short, long):
    with pytest.raises(ValidationError):
        MaCrossParams(short_period=short, long_period=long)


# ---------------------------------------------------------------------------
# Crossover detection
# ---------------------------------------------------------------------------


def test_bullish_crossover_is_detected_on_the_first_close_above():
    prices = np.concatenate([np.linspace(120, 80, 60), np.linspace(80, 130, 60)])  # down, then up
    out = run(prices, short=5, long=20)
    ref = ref_crossovers(prices, 5, 20)
    assert ref and ref[0][1] == "bullish"
    first = out["crossovers"][0]
    assert first["signal"] == "bullish"
    assert first["date"] == pd.bdate_range(datetime.date(2022, 1, 3), periods=len(prices))[ref[0][0]].date().isoformat()
    # at the crossover bar the short average is above the long one, one bar earlier it was not
    i = ref[0][0]
    assert np.mean(prices[i - 4: i + 1]) > np.mean(prices[i - 19: i + 1])
    assert np.mean(prices[i - 5: i]) <= np.mean(prices[i - 20: i])


def test_bearish_crossover_is_detected():
    prices = np.concatenate([np.linspace(80, 130, 60), np.linspace(130, 80, 60)])  # up, then down
    out = run(prices, short=5, long=20)
    assert out["crossovers"][0]["signal"] == "bearish"
    assert out["latest_crossover"]["signal"] == "bearish"
    assert out["current"]["trend"] == "bearish"


def test_all_historical_crossovers_match_an_independent_reference():
    prices = wave()
    out = run(prices, short=10, long=40, max_signals=500)
    ref = ref_crossovers(prices, 10, 40)
    dates = pd.bdate_range(datetime.date(2022, 1, 3), periods=len(prices))
    assert len(ref) >= 6  # the fixture really exercises many crossovers
    assert [(c["date"], c["signal"]) for c in out["crossovers"]] == [
        (dates[i].date().isoformat(), kind) for i, kind in ref]
    assert out["summary"]["bullish_crossovers"] == sum(1 for _, k in ref if k == "bullish")
    assert out["summary"]["bearish_crossovers"] == sum(1 for _, k in ref if k == "bearish")
    # alternating: a bullish crossover can only follow a bearish one
    kinds = [c["signal"] for c in out["crossovers"]]
    assert all(a != b for a, b in zip(kinds, kinds[1:]))
    gaps = [c["bars_since_previous_crossover"] for c in out["crossovers"]]
    assert gaps[0] is None and all(g and g > 0 for g in gaps[1:])


def test_no_crossover_in_a_steady_uptrend_even_though_the_short_ma_is_above_the_long_ma():
    prices = np.linspace(50, 200, 300)
    out = run(prices, short=10, long=40)
    assert out["current"]["trend"] == "bullish"            # an existing bullish relationship ...
    assert out["crossovers"] == [] and out["latest_crossover"] is None   # ... is not a crossover
    assert out["current"]["crossover_on_latest_bar"] is False and out["current"]["bars_since_crossover"] is None
    assert out["interpretation"]["classification"] == "bullish_trend"
    assert any("No crossover" in w for w in out["warnings"])


def test_a_crossover_on_the_latest_bar_is_flagged():
    prices = np.concatenate([np.linspace(120, 80, 80), np.linspace(80, 130, 60)])
    ref = ref_crossovers(prices, 5, 20)
    cut = ref[0][0] + 1  # end the series on the first bullish crossover bar
    out = run(prices[:cut], short=5, long=20)
    assert out["current"]["crossover_on_latest_bar"] is True and out["current"]["bars_since_crossover"] == 0
    assert out["interpretation"]["classification"] == "bullish_crossover"
    assert out["latest_crossover"]["date"] == out["current"]["date"]
    # the previous bar had the short average at or below the long average
    assert out["current"]["previous_short_ma"] <= out["current"]["previous_long_ma"]
    assert out["current"]["short_ma"] > out["current"]["long_ma"]


def test_constant_prices_have_equal_averages_and_no_crossovers():
    out = run(np.full(120, 100.0), short=5, long=20)
    assert out["current"]["trend"] == "neutral" and out["crossovers"] == []


def test_current_values_and_price_relative_to_both_averages():
    prices = wave()
    out = run(prices, short=10, long=40)
    cur = out["current"]
    s_now, l_now = np.mean(prices[-10:]), np.mean(prices[-40:])
    s_prev, l_prev = np.mean(prices[-11:-1]), np.mean(prices[-41:-1])
    assert cur["short_ma"] == pytest.approx(s_now, abs=1e-3) and cur["long_ma"] == pytest.approx(l_now, abs=1e-3)
    assert cur["previous_short_ma"] == pytest.approx(s_prev, abs=1e-3)
    assert cur["previous_long_ma"] == pytest.approx(l_prev, abs=1e-3)
    assert cur["close"] == pytest.approx(prices[-1], abs=1e-3)
    assert cur["price_vs_short_ma_pct"] == pytest.approx((prices[-1] / s_now - 1) * 100, abs=2e-3)
    assert cur["price_vs_long_ma_pct"] == pytest.approx((prices[-1] / l_now - 1) * 100, abs=2e-3)
    hi, lo = max(s_now, l_now), min(s_now, l_now)
    assert cur["price_position"] == ("above_both" if prices[-1] > hi else "below_both" if prices[-1] < lo else "between")


def test_ema_option_uses_exponential_averages():
    prices = wave()
    out = run(prices, short=10, long=40, ma_type="ema")
    expected = pd.Series(prices).ewm(span=10, adjust=False, min_periods=10).mean().iloc[-1]
    assert out["current"]["short_ma"] == pytest.approx(expected, abs=1e-3)
    assert out["parameters"]["ma_type"] == "ema"


# ---------------------------------------------------------------------------
# Insufficient history, look-ahead, completed candles
# ---------------------------------------------------------------------------


def test_insufficient_history_is_reported_as_unavailable():
    with pytest.raises(Set3StrategyUnavailable, match="at least 41"):
        run(wave(40), short=10, long=40)


def test_exactly_long_period_plus_one_bars_is_enough():
    out = run(wave(41), short=10, long=40)
    assert out["current"]["previous_date"] != out["current"]["date"]
    assert out["summary"]["bars_evaluated"] == 2


def test_no_look_ahead_appending_future_bars_never_changes_past_signals():
    prices = wave(420)
    full = run(prices, short=10, long=40, max_signals=500)
    for cut in (150, 250, 333):
        part = run(prices[:cut], short=10, long=40, max_signals=500)
        last = part["current"]["date"]
        assert part["crossovers"] == [c for c in full["crossovers"] if c["date"] <= last]


def test_todays_incomplete_bar_is_excluded_and_not_cached_during_the_session(monkeypatch):
    prices = wave(120)
    rows = rows_for(prices)
    today = rows[-1].date
    during = datetime.datetime.combine(today, datetime.time(11, 0), tzinfo=ET)
    monkeypatch.setattr(technical, "_now_et", lambda: during)
    params = MaCrossParams(short_period=10, long_period=40)
    out = technical.compute_moving_average_cross(
        Set3Context(symbol="VOO", prices=prices_to_frame(rows), params=params))
    assert out["current"]["date"] == rows[-2].date.isoformat()
    assert any("not completed" in w for w in out["warnings"])
    assert CATEGORY_REGISTRIES["technical"][MA_CROSS_ID].cacheable(params) is False

    after = datetime.datetime.combine(today, datetime.time(17, 0), tzinfo=ET)
    monkeypatch.setattr(technical, "_now_et", lambda: after)
    out = technical.compute_moving_average_cross(
        Set3Context(symbol="VOO", prices=prices_to_frame(rows), params=params))
    assert out["current"]["date"] == today.isoformat()
    assert CATEGORY_REGISTRIES["technical"][MA_CROSS_ID].cacheable(params) is True


def test_historical_forward_statistics_are_descriptive_and_consistent():
    prices = wave()
    out = run(prices, short=10, long=40)
    by = {(o["signal"], o["horizon_bars"]): o for o in out["historical_outcomes"]}
    assert set(by) == {(s, h) for s in ("bullish", "bearish") for h in (20, 60, 120)}
    n_bull = out["summary"]["bullish_crossovers"]
    assert 0 < by[("bullish", 20)]["observations"] <= n_bull
    assert by[("bullish", 20)]["observations"] >= by[("bullish", 120)]["observations"]
    assert 0 <= by[("bullish", 20)]["positive_share_pct"] <= 100


def test_chart_data_and_limits_are_honoured():
    out = run(wave(), short=10, long=40, series_points=50, max_signals=2)
    assert len(out["chart_data"]) == 50 and len(out["crossovers"]) <= 2
    marked = [p for p in out["chart_data"] if p["signal"]]
    assert all(p["signal"] in ("bullish", "bearish") for p in marked)
    assert out["chart_data"][-1]["date"] == out["current"]["date"]


# ---------------------------------------------------------------------------
# HTTP endpoint (the existing technical_set3 route)
# ---------------------------------------------------------------------------

URL = "/api/etfs/VOO/strategies/technical_set3"


class FakeCache:
    def __init__(self):
        self.store, self.sets, self.gets = {}, [], []

    async def get_json(self, key):
        self.gets.append(key)
        return self.store.get(key)

    async def set_json(self, key, value, ttl=None):
        self.store[key] = value
        self.sets.append(key)


@pytest.fixture
def client(monkeypatch):
    rows = {"VOO": rows_for(wave(700, amp=8, period=40, drift=0.03))}
    cache = FakeCache()

    async def load_prices(db, symbol, limit=None):
        return rows.get(symbol, [])

    async def latest(db, symbol):
        r = rows.get(symbol)
        return r[-1].date if r else None

    monkeypatch.setattr(registry_router, "load_prices", load_prices)
    monkeypatch.setattr(registry_router, "_latest_price_date", latest)
    monkeypatch.setattr(registry_router, "cache", cache)

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(registry_router.router, prefix="/api")

    async def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    c = TestClient(app, raise_server_exceptions=False)
    c.rows, c.cache = rows, cache
    return c


def test_endpoint_defaults_to_60_200_and_matches_the_schema(client):
    r = client.get(URL + "?strategies=moving_average_cross")
    assert r.status_code == 200, r.text
    parsed = ApiResponse[TechnicalSet3Response].model_validate(r.json())
    res: MaCrossResult = parsed.data.strategies.moving_average_cross
    assert res.parameters.short_period == 60 and res.parameters.long_period == 200
    assert res.category == "technical" and res.calculation_status == "ok"
    d = r.json()["data"]["strategies"]["movingAverageCross"]
    for field in ("current", "latestCrossover", "crossovers", "summary", "historicalOutcomes",
                  "chartData", "interpretation", "parameters"):
        assert field in d, field
    for field in ("shortMa", "longMa", "previousShortMa", "previousLongMa", "close", "trend",
                  "priceVsShortMaPct", "priceVsLongMaPct", "pricePosition", "crossoverOnLatestBar"):
        assert field in d["current"], field
    assert [s["key"] for s in r.json()["data"]["registeredStrategies"]] == ["rsi_macd_strategy", MA_CROSS_ID, "market_profile"]


def test_endpoint_accepts_configurable_periods(client):
    r = client.get(URL + "?strategies=moving_average_cross&short_period=20&long_period=50&ma_type=ema")
    p = r.json()["data"]["strategies"]["movingAverageCross"]["parameters"]
    assert (p["shortPeriod"], p["longPeriod"], p["maType"]) == (20, 50, "ema")


@pytest.mark.parametrize("query", [
    "short_period=200&long_period=60", "short_period=60&long_period=60", "short_period=1",
    "long_period=2000", "ma_type=wma", "ma_max_signals=-1",
])
def test_endpoint_validation_returns_422_envelope(client, query):
    r = client.get(URL + "?strategies=moving_average_cross&" + query)
    assert r.status_code == 422 and r.json()["success"] is False and r.json()["data"] is None


def test_endpoint_reports_insufficient_history_without_failing(client):
    client.rows["VOO"] = rows_for(wave(120))  # fewer than 201 bars
    r = client.get(URL + "?strategies=moving_average_cross")
    assert r.status_code == 200
    assert r.json()["data"]["strategies"]["movingAverageCross"] is None
    assert "moving_average_cross" in r.json()["data"]["unavailable"]
    assert "at least 201" in r.json()["data"]["unavailable"]["moving_average_cross"]


def test_existing_rsi_macd_strategy_still_works_next_to_it(client):
    r = client.get(URL)
    st = r.json()["data"]["strategies"]
    assert st["rsiMacdStrategy"] is not None and st["movingAverageCross"] is not None
    only = client.get(URL + "?strategies=rsi_macd_strategy").json()["data"]["strategies"]
    assert only["rsiMacdStrategy"] is not None and only["movingAverageCross"] is None


def test_unknown_symbol_is_404_and_post_is_not_allowed(client):
    assert client.get("/api/etfs/NOPE/strategies/technical_set3?strategies=moving_average_cross").status_code == 404
    assert client.post(URL, json={}).status_code == 405


def test_results_use_the_set3_cache_namespace_and_are_reused(client):
    client.get(URL + "?strategies=moving_average_cross")
    assert client.cache.sets and all(k.startswith("tw:set3:technical:VOO:") for k in client.cache.sets)
    before = len(client.cache.sets)
    client.get(URL + "?strategies=moving_average_cross")
    assert len(client.cache.sets) == before  # served from the cache
    client.get(URL + "?strategies=moving_average_cross&short_period=30")
    assert len(client.cache.sets) == before + 1  # different parameters -> different key
