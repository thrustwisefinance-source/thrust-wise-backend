"""
API tests for the additive Set 3 endpoints:

    GET  /api/etfs/{symbol}/strategies/quantitative_set3   (+ asymmetric_volatility_persistence,
                                                             fed_model_relative_valuation)
    GET  /api/scanners/quantitative_set3

The real routers are mounted on a throwaway FastAPI app in the same order as
app/main.py. DB access, yfinance and Redis are replaced by fakes.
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

from app.database import get_db  # noqa: E402
from app.exceptions import register_exception_handlers  # noqa: E402
from app.routers import scanners_set3, strategies_set3  # noqa: E402
from app.routers import strategy_set3 as registry_router  # noqa: E402
from app.scanners.set_3_scanners.services import cache_service as scanner_cache  # noqa: E402
from app.scanners.set_3_scanners.services import stock_data_service as sds  # noqa: E402
from app.schemas.common import ApiResponse  # noqa: E402
from app.schemas.scanners_set3 import CompositeScanResponse  # noqa: E402
from app.schemas.strategies_set3 import QuantitativeSet3ExtendedResponse  # noqa: E402
from app.strategies.set_3_strategies.quantitative_models import (  # noqa: E402
    asymmetric_volatility_persistence as avp,
)
from app.strategies.set_3_strategies.services import cache_service as strat_cache  # noqa: E402
from app.strategies.set_3_strategies.services import data_service  # noqa: E402
from app.strategies.set_3_strategies.services.data_service import (  # noqa: E402
    EarningsYieldInput,
    Set3DataUnavailable,
    TreasuryYieldInput,
)

AVP_ID = "asymmetric_volatility_persistence"
FED_ID = "fed_model_relative_valuation"
RAND_ID = "randomized_investment_simulation"
BAYES_ID = "bayesian_return_risk_model"
SPC_ID = "statistical_control_chart_strategy"
RSI_MACD_ID = "rsi_macd_strategy"
Q = "/api/etfs/VOO/strategies/quantitative_set3"
FAST = "avp_garch_enabled=false&iterations=5&seed=1&"  # keep the suite quick & deterministic


def make_rows(n=600, start=datetime.date(2023, 1, 2), seed=7, base=100.0):
    rng = np.random.default_rng(seed)
    price = base * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n)))
    dates = pd.bdate_range(start, periods=n)
    return [
        types.SimpleNamespace(date=d.date(), close=float(p), adjusted_close=float(p), volume=1000)
        for d, p in zip(dates, price, strict=True)
    ]


class FakeCache:
    def __init__(self, broken=False):
        self.store, self.sets, self.gets, self.broken = {}, [], [], broken

    async def get_json(self, key):
        self.gets.append(key)
        if self.broken:
            raise ConnectionError("redis down")
        return self.store.get(key)

    async def set_json(self, key, value, ttl=None):
        if self.broken:
            raise ConnectionError("redis down")
        self.store[key] = value
        self.sets.append(key)


def make_treasury(n=300):
    end = data_service.utc_today()
    idx = pd.bdate_range(end=pd.Timestamp(end), periods=n)
    s = pd.Series(np.linspace(3.6, 4.2, n), index=idx)
    return TreasuryYieldInput(series=s, source="fake ^TNX", dropped_observations=0,
                              as_of=s.index[-1].date())


@pytest.fixture
def env(monkeypatch):
    rows = {"VOO": make_rows(seed=1), "SHY": make_rows(seed=2, base=80.0), "SPY": make_rows(seed=3, base=400.0)}
    cache = FakeCache()
    calls = {"avp": 0, "ey": 0, "ty": 0, "stock": 0}

    async def newest(db, symbol):
        r = rows.get(symbol)
        return r[-1].date if r else None

    async def load_frame(db, symbol):
        from app.strategies.set_3_strategies.common import prices_to_frame
        return prices_to_frame(rows.get(symbol, []))

    # ETF strategy side
    monkeypatch.setattr(strategies_set3, "_newest_price_date", newest)
    monkeypatch.setattr(data_service, "load_etf_price_frame", load_frame)
    monkeypatch.setattr(strat_cache, "cache", cache)
    real_compute = avp.compute_asymmetric_volatility_persistence

    def counting_compute(*a, **k):
        calls["avp"] += 1
        return real_compute(*a, **k)

    monkeypatch.setattr(avp, "compute_asymmetric_volatility_persistence", counting_compute)

    async def fake_ey(symbol, basis):
        calls["ey"] += 1
        return EarningsYieldInput(pe_ratio=25.0, pe_basis=basis, field_name="trailingPE",
                                  source="fake yfinance", as_of=data_service.utc_today())

    async def fake_ty(years):
        calls["ty"] += 1
        return make_treasury()

    monkeypatch.setattr(data_service, "fetch_etf_earnings_yield", fake_ey)
    monkeypatch.setattr(data_service, "fetch_treasury_yield_history", fake_ty)

    # existing registry router (randomized simulation) - same fakes the existing tests use
    async def fake_load_prices(db, symbol, limit=None):
        return rows.get(symbol, [])

    async def fake_latest(db, symbol):
        r = rows.get(symbol)
        return r[-1].date if r else None

    monkeypatch.setattr(registry_router, "load_prices", fake_load_prices)
    monkeypatch.setattr(registry_router, "_latest_price_date", fake_latest)
    monkeypatch.setattr(registry_router, "cache", cache)

    # scanner side
    monkeypatch.setattr(scanner_cache, "cache", cache)
    stocks = {}

    async def fake_stock(symbol, ma, rsi):
        calls["stock"] += 1
        behaviour = stocks[symbol]
        if isinstance(behaviour, Exception):
            raise behaviour
        close, pe, de = behaviour
        return sds.StockInputs(symbol, close, pe, de, None if de is None else de * 100)

    monkeypatch.setattr(sds, "fetch_stock_inputs", fake_stock)

    app = FastAPI()
    register_exception_handlers(app)
    # same relative order as app/main.py
    app.include_router(strategies_set3.router, prefix="/api")
    app.include_router(scanners_set3.router, prefix="/api")
    app.include_router(registry_router.router, prefix="/api")

    async def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    client = TestClient(app, raise_server_exceptions=False)
    client.rows, client.cache, client.calls, client.stocks, client.app_ = rows, cache, calls, stocks, app
    client.monkeypatch = monkeypatch
    return client


def zigzag_up(n=120):
    base = 100 + 0.2 * np.arange(n)
    idx = pd.bdate_range(end=pd.Timestamp("2026-11-10"), periods=n)
    return pd.Series(base + np.where(np.arange(n) % 2 == 0, 1.5, -1.5), index=idx)


# ===========================================================================
# ETF strategies: quantitative_set3
# ===========================================================================


def test_quantitative_set3_returns_the_three_independent_strategies(env):
    r = env.get(Q + "?" + FAST)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["success"] is True
    data = body["data"]
    assert data["symbol"] == "VOO" and data["category"] == "quantitative" and data["setName"] == "set3"
    assert [s["key"] for s in data["registeredStrategies"]] == [
        RAND_ID, AVP_ID, FED_ID, BAYES_ID, SPC_ID, "short_iron_condor", "compound_growth_calculator",
        "money_flow_divergence"]
    st = data["strategies"]
    assert st["shortIronCondor"] is None and st["compoundGrowthCalculator"] is None  # opt-in strategies
    assert st["moneyFlowDivergence"] is None  # opt-in: needs strategies=money_flow_divergence
    assert st["randomizedInvestmentSimulation"] is not None  # existing strategy preserved
    for key, sid in (("asymmetricVolatilityPersistence", AVP_ID), ("fedModelRelativeValuation", FED_ID)):
        s = st[key]
        for field in ("strategyId", "strategyName", "category", "description", "parameters",
                      "calculatedValues", "historicalSeries", "chartData", "interpretation",
                      "dataAvailability", "calculationStatus", "error"):
            assert field in s, (key, field)
        assert s["strategyId"] == sid and s["category"] == "quantitative"
        assert s["error"] is None


def test_response_validates_against_the_declared_schema(env):
    parsed = ApiResponse[QuantitativeSet3ExtendedResponse].model_validate(env.get(Q + "?" + FAST).json())
    s = parsed.data.strategies
    assert s.asymmetric_volatility_persistence.calculation_status == "ok"
    assert s.fed_model_relative_valuation.calculation_status == "ok"
    assert s.fed_model_relative_valuation.calculated_values.earnings_yield_pct == pytest.approx(4.0)
    assert s.asymmetric_volatility_persistence.parameters.vol_window == 21


def test_avp_content_and_parameters_are_wired_through(env):
    r = env.get(Q + "?strategies=" + AVP_ID + "&avp_garch_enabled=false&avp_vol_window=10"
                "&avp_acf_max_lag=7&avp_return_type=simple&avp_series_points=50")
    s = r.json()["data"]["strategies"]["asymmetricVolatilityPersistence"]
    assert s["parameters"]["volWindow"] == 10 and s["parameters"]["returnType"] == "simple"
    assert len(s["calculatedValues"]["autocorrelation"]["values"]) == 7
    assert s["calculatedValues"]["rollingVolatility"]["window"] == 10
    assert len(s["historicalSeries"]["dates"]) == 50
    assert s["calculatedValues"]["garch"]["status"] == "disabled"
    assert s["dataAvailability"]["status"] == "available"


def test_fed_content_and_parameters_are_wired_through(env):
    r = env.get(Q + "?strategies=" + FED_ID + "&fed_pe_basis=forward&fed_neutral_band_pct=3&fed_lookback_years=2")
    s = r.json()["data"]["strategies"]["fedModelRelativeValuation"]
    cv = s["calculatedValues"]
    assert s["parameters"] == {"lookbackYears": 2, "peBasis": "forward", "neutralBandPct": 3.0,
                               "chartMaxPoints": 400, "includeGranger": True}
    assert cv["peBasis"] == "forward" and cv["relativeValuation"] == "approximately_equal"  # |4.0-4.2| < 3
    assert s["historicalSeries"]["earningsYieldHistoryAvailable"] is False
    assert cv["grangerCausality"]["status"] == "unavailable"


def test_strategies_filter_runs_only_the_selected_ones(env):
    r = env.get(Q + "?strategies=" + FED_ID)
    st = r.json()["data"]["strategies"]
    assert st["fedModelRelativeValuation"] is not None
    assert st["asymmetricVolatilityPersistence"] is None and st["randomizedInvestmentSimulation"] is None
    assert env.calls["avp"] == 0


def test_unknown_strategy_key_is_rejected(env):
    r = env.get(Q + "?strategies=nope")
    assert r.status_code == 422 and r.json()["success"] is False
    assert "Unknown quantitative_set3 strategies: nope" in r.json()["message"]


@pytest.mark.parametrize("qs", [
    "avp_vol_window=1", "avp_acf_max_lag=0", "avp_acf_max_lag=500", "avp_garch_model=egarch",
    "avp_return_type=arith", "avp_garch_max_observations=10", "avp_shock_threshold_sigma=-1",
    "fed_lookback_years=0", "fed_lookback_years=99", "fed_pe_basis=peg",
    "fed_neutral_band_pct=-1", "avp_vol_window=abc",
])
def test_invalid_query_parameters_return_422_envelope(env, qs):
    r = env.get(Q + "?" + qs)
    assert r.status_code == 422
    assert r.json()["success"] is False and r.json()["data"] is None and r.json()["message"]
    assert env.calls["avp"] == 0 and env.calls["ey"] == 0  # nothing computed for bad input


def test_unknown_etf_is_404_like_the_existing_api(env):
    r = env.get("/api/etfs/NOPE/strategies/quantitative_set3")
    assert r.status_code == 404
    assert r.json() == {"data": None, "success": False, "message": "Unknown ETF symbol: NOPE"}


def test_new_response_is_a_superset_of_the_existing_quantitative_response(env):
    """Same envelope + identical randomizedInvestmentSimulation as the registry router."""
    legacy_app = FastAPI()
    register_exception_handlers(legacy_app)
    legacy_app.include_router(registry_router.router, prefix="/api")
    legacy_app.dependency_overrides[get_db] = env.app_.dependency_overrides[get_db]
    legacy = TestClient(legacy_app, raise_server_exceptions=False).get(
        Q + "?iterations=5&seed=1").json()["data"]
    new = env.get(Q + "?" + FAST).json()["data"]
    assert set(legacy) <= set(new)
    assert set(legacy["strategies"]) <= set(new["strategies"])
    assert new["strategies"]["randomizedInvestmentSimulation"] == legacy["strategies"]["randomizedInvestmentSimulation"]


def test_other_four_set3_categories_are_still_served_by_the_registry_router(env):
    for cat in ("technical", "regime", "calendar", "portfolio"):
        r = env.get(f"/api/etfs/VOO/strategies/{cat}_set3")
        assert r.status_code == 200 and r.json()["data"]["category"] == cat
        expected = [RSI_MACD_ID, "moving_average_cross", "market_profile"] if cat == "technical" else []
        assert [s["key"] for s in r.json()["data"]["registeredStrategies"]] == expected


def test_composite_scoring_is_not_exposed_through_etf_strategy_apis(env):
    for cat in ("technical", "quantitative", "regime", "calendar", "portfolio"):
        text = env.get(f"/api/etfs/VOO/strategies/{cat}_set3?{FAST}").text
        assert "technical_fundamental_composite" not in text
        assert "technicalFundamentalComposite" not in text


# ---- applicability / data availability -------------------------------------


def test_bond_etf_fed_model_is_not_applicable_without_provider_calls(env):
    r = env.get("/api/etfs/SHY/strategies/quantitative_set3?strategies=" + FED_ID + "," + AVP_ID +
                "&avp_garch_enabled=false")
    st = r.json()["data"]["strategies"]
    assert st["fedModelRelativeValuation"]["calculationStatus"] == "not_applicable"
    assert st["fedModelRelativeValuation"]["calculatedValues"] is None
    assert env.calls["ey"] == 0 and env.calls["ty"] == 0
    assert st["asymmetricVolatilityPersistence"]["calculationStatus"] == "ok"  # independent
    assert FED_ID in r.json()["data"]["unavailable"]
    assert "not an equity ETF" in r.json()["message"]


def test_missing_earnings_yield_is_reported_not_fabricated(env):
    async def no_ey(symbol, basis):
        raise Set3DataUnavailable("No valid positive trailing P/E (trailingPE) is available for VOO")

    env.monkeypatch.setattr(data_service, "fetch_etf_earnings_yield", no_ey)
    r = env.get(Q + "?strategies=" + FED_ID)
    fedm = r.json()["data"]["strategies"]["fedModelRelativeValuation"]
    assert fedm["calculationStatus"] == "partial" and fedm["calculatedValues"] is None
    assert fedm["historicalSeries"]["earningsYield"] == []
    assert "trailingPE" in r.json()["data"]["unavailable"][FED_ID]


def test_avp_reports_not_ingested_when_no_prices_exist(env):
    env.rows["VOO"] = []
    env.monkeypatch.setattr(strategies_set3, "_newest_price_date", lambda db, s: _none())
    r = env.get(Q + "?strategies=" + AVP_ID + "," + FED_ID)
    st = r.json()["data"]["strategies"]
    assert st["asymmetricVolatilityPersistence"]["calculationStatus"] == "unavailable"
    assert "not been ingested" in st["asymmetricVolatilityPersistence"]["dataAvailability"]["message"]
    assert st["fedModelRelativeValuation"]["calculationStatus"] == "ok"  # independent of prices


async def _none():
    return None


def test_short_history_gives_unavailable_with_message(env):
    env.rows["VOO"] = make_rows(n=30)
    r = env.get(Q + "?strategies=" + AVP_ID)
    s = r.json()["data"]["strategies"]["asymmetricVolatilityPersistence"]
    assert s["calculationStatus"] == "unavailable" and s["calculatedValues"] is None
    assert "Insufficient history" in s["dataAvailability"]["message"]
    assert r.json()["data"]["unavailable"][AVP_ID]


# ---- error isolation -------------------------------------------------------


def test_avp_failure_does_not_break_the_other_strategies(env):
    def boom(*a, **k):
        raise RuntimeError("numpy exploded: secret path /srv/x")

    env.monkeypatch.setattr(avp, "compute_asymmetric_volatility_persistence", boom)
    r = env.get(Q + "?" + FAST)
    assert r.status_code == 200
    st = r.json()["data"]["strategies"]
    assert st["asymmetricVolatilityPersistence"]["calculationStatus"] == "error"
    assert st["asymmetricVolatilityPersistence"]["error"]
    assert "secret" not in r.text
    assert st["fedModelRelativeValuation"]["calculationStatus"] == "ok"
    assert st["randomizedInvestmentSimulation"] is not None
    assert AVP_ID in r.json()["data"]["unavailable"]


def test_fed_provider_failure_does_not_break_the_other_strategies(env):
    async def boom(symbol, basis):
        raise RuntimeError("yahoo 500")

    async def boom2(years):
        raise RuntimeError("yahoo 500")

    env.monkeypatch.setattr(data_service, "fetch_etf_earnings_yield", boom)
    env.monkeypatch.setattr(data_service, "fetch_treasury_yield_history", boom2)
    r = env.get(Q + "?" + FAST)
    st = r.json()["data"]["strategies"]
    assert st["fedModelRelativeValuation"]["calculationStatus"] == "unavailable"
    assert st["asymmetricVolatilityPersistence"]["calculationStatus"] == "ok"
    assert st["randomizedInvestmentSimulation"] is not None


def test_randomized_failure_does_not_break_the_new_strategies(env):
    async def boom(*a, **k):
        raise RuntimeError("sim exploded")

    env.monkeypatch.setattr(registry_router, "_run_category", boom)
    r = env.get(Q + "?avp_garch_enabled=false")
    d = r.json()["data"]
    assert r.status_code == 200
    assert d["strategies"]["randomizedInvestmentSimulation"] is None
    assert RAND_ID in d["unavailable"]
    assert d["strategies"]["asymmetricVolatilityPersistence"]["calculationStatus"] == "ok"
    assert d["strategies"]["fedModelRelativeValuation"]["calculationStatus"] == "ok"


def test_failed_results_are_never_cached(env):
    def boom(*a, **k):
        raise RuntimeError("x")

    env.monkeypatch.setattr(avp, "compute_asymmetric_volatility_persistence", boom)
    env.get(Q + "?strategies=" + AVP_ID)
    assert env.cache.sets == []


# ---- cache isolation -------------------------------------------------------


def test_cache_keys_live_in_the_set3_namespace_only(env):
    env.get(Q + "?" + FAST)
    newest = env.rows["VOO"][-1].date.isoformat()
    assert env.cache.sets, "expected cache writes"
    assert all(k.startswith("tw:set3:") for k in env.cache.sets + env.cache.gets)
    assert not any(k.startswith("tw:v") for k in env.cache.sets + env.cache.gets)
    mine = [k for k in env.cache.sets if k.startswith(f"tw:set3:quantitative:VOO:{newest}:")]
    assert len(mine) >= 2  # AVP + Fed (the existing simulation writes its own Set 3 key)
    for k in mine:
        assert len(k.split(":")[-1]) == 16  # fingerprint


def test_second_identical_request_is_served_from_cache(env):
    url = Q + "?strategies=" + AVP_ID + "," + FED_ID + "&avp_garch_enabled=false"
    first = env.get(url).json()["data"]["strategies"]
    assert env.calls["avp"] == 1 and env.calls["ey"] == 1
    second = env.get(url).json()["data"]["strategies"]
    assert env.calls["avp"] == 1 and env.calls["ey"] == 1 and env.calls["ty"] == 1
    assert second == first


def test_different_parameters_never_reuse_each_others_cache_entries(env):
    base = Q + "?strategies=" + AVP_ID + "," + FED_ID + "&avp_garch_enabled=false"
    env.get(base)
    env.get(base + "&avp_vol_window=10")
    assert env.calls["avp"] == 2 and env.calls["ey"] == 1  # fed params unchanged -> cached
    env.get(base + "&fed_pe_basis=forward")
    assert env.calls["ey"] == 2 and env.calls["avp"] == 2
    keys = [k for k in env.cache.sets if ":VOO:" in k]
    assert len(set(keys)) == len(keys) == 4


def test_new_price_date_produces_a_new_cache_key(env):
    url = Q + "?strategies=" + AVP_ID + "&avp_garch_enabled=false"
    env.get(url)
    env.rows["VOO"] = make_rows(n=601, seed=1)  # one more trading day ingested
    env.get(url)
    assert env.calls["avp"] == 2
    assert len({k.split(":")[3 + 1] for k in env.cache.sets if ":VOO:" in k}) == 2


def test_redis_failure_falls_back_to_computation(env):
    env.monkeypatch.setattr(strat_cache, "cache", FakeCache(broken=True))
    r = env.get(Q + "?strategies=" + AVP_ID + "," + FED_ID + "&avp_garch_enabled=false")
    st = r.json()["data"]["strategies"]
    assert r.status_code == 200
    assert st["asymmetricVolatilityPersistence"]["calculationStatus"] == "ok"
    assert st["fedModelRelativeValuation"]["calculationStatus"] == "ok"


def test_corrupt_cache_entry_is_ignored(env):
    url = Q + "?strategies=" + AVP_ID + "&avp_garch_enabled=false"
    env.get(url)
    key = next(k for k in env.cache.sets if ":VOO:" in k)
    env.cache.store[key] = {"strategyId": "garbage"}
    r = env.get(url)
    assert r.json()["data"]["strategies"]["asymmetricVolatilityPersistence"]["calculationStatus"] == "ok"


# ===========================================================================
# Stock scanner: GET /api/scanners/quantitative_set3
#   (automatic S&P 500 universe scan - no request body, no symbol list)
# ===========================================================================

S = "/api/scanners/quantitative_set3"
OLD_POST = "/api/scanners/quantitative_set3"


def _members(*symbols, **meta):
    return [types.SimpleNamespace(symbol=s, name=f"{s} Inc.", sector=meta.get("sector"),
                                  industry=meta.get("industry")) for s in symbols]


def _patch_universe(env, members):
    async def get_universe(db, key):
        return members

    env.monkeypatch.setattr(scanners_set3.scanner_universe, "get_stock_universe", get_universe)


def scan_get(env, symbols, query="", **meta):
    """Patch the universe to ``symbols`` and call the GET (the endpoint has no symbol input)."""
    _patch_universe(env, _members(*symbols, **meta))
    return env.get(S + ("?" + query if query else ""))


def test_scanner_returns_scores_with_full_breakdown(env):
    env.stocks["AAPL"] = (zigzag_up(), 12.0, 0.4)
    r = scan_get(env, ["AAPL"])
    assert r.status_code == 200, r.text
    parsed = ApiResponse[CompositeScanResponse].model_validate(r.json())
    res = parsed.data.results[0]
    assert res.symbol == "AAPL" and res.total_score == 4 and res.max_score == 4
    assert res.calculation_status == "complete" and res.error is None
    assert res.company_name == "AAPL Inc." and res.rank == 1 and res.classification == "strong"
    assert res.technical_score.score == 2 and res.fundamental_score.score == 2
    raw = r.json()["data"]["results"][0]
    for field in ("symbol", "companyName", "currentPrice", "movingAverage", "priceAboveMa", "rsi",
                  "rsiBelowUpper", "forwardPe", "forwardPeBelowThreshold", "debtToEquity",
                  "debtToEquityBelowThreshold", "individualScores", "totalScore", "maxScore",
                  "rank", "classification", "technicalScore", "fundamentalScore",
                  "rsiOpportunity", "dataAvailability", "calculationStatus", "error"):
        assert field in raw, field
    assert raw["individualScores"] == {"priceAboveMa": 1, "rsiBelowUpper": 1,
                                       "forwardPeBelowThreshold": 1, "debtToEquityBelowThreshold": 1}
    assert raw["technicalScore"]["breakdown"] == {"priceAboveMa": 1, "rsiBelowUpper": 1}
    assert raw["fundamentalScore"]["breakdown"] == {"forwardPeBelowThreshold": 1,
                                                    "debtToEquityBelowThreshold": 1}
    assert raw["rsiOpportunity"]["threshold"] == 30.0
    data = r.json()["data"]
    assert data["parameters"]["maPeriod"] == 50
    assert data["universe"] == "sp500" and data["universeSize"] == 1
    assert data["pagination"] == {"total": 1, "limit": 100, "offset": 0, "returned": 1, "hasMore": False}


def test_get_needs_no_body_and_no_symbols_and_scans_the_whole_universe(env):
    for s in ("AAA", "BBB", "CCC"):
        env.stocks[s] = (zigzag_up(), 12.0, 0.4)
    r = scan_get(env, ["AAA", "BBB", "CCC"])  # plain GET, nothing but the (default) universe
    assert r.status_code == 200
    assert {x["symbol"] for x in r.json()["data"]["results"]} == {"AAA", "BBB", "CCC"}
    assert env.calls["stock"] == 3
    assert r.json()["data"]["summary"]["requested"] == 3


def test_old_post_route_is_gone_and_get_is_the_only_method(env):
    assert env.post(OLD_POST, json={"symbols": ["AAPL"]}).status_code in (404, 405)
    assert env.post(S, json={}).status_code == 405


def test_scanner_configurable_thresholds_via_query_params(env):
    env.stocks["AAPL"] = (zigzag_up(), 12.0, 0.4)
    r = scan_get(env, ["AAPL"], "forward_pe_threshold=10&debt_to_equity_threshold=0.3&ma_period=30"
                 "&rsi_period=10&rsi_upper_threshold=40&rsi_opportunity_threshold=20")
    res = r.json()["data"]["results"][0]
    assert res["forwardPeBelowThreshold"]["status"] == "failed"
    assert res["debtToEquityBelowThreshold"]["status"] == "failed"
    assert res["rsiBelowUpper"]["status"] == "failed"  # RSI > 40
    assert res["totalScore"] == 1  # only price > 30d MA
    assert res["classification"] == "weak"
    assert r.json()["data"]["parameters"] == {
        "maPeriod": 30, "rsiPeriod": 10, "rsiUpperThreshold": 40.0, "rsiOpportunityThreshold": 20.0,
        "forwardPeThreshold": 10.0, "debtToEquityThreshold": 0.3}


def test_scanner_missing_fundamentals_are_unavailable_not_zero(env):
    env.stocks["XYZ"] = (zigzag_up(), None, None)
    res = scan_get(env, ["XYZ"]).json()["data"]["results"][0]
    assert res["forwardPe"] is None and res["debtToEquity"] is None
    assert res["forwardPeBelowThreshold"]["status"] == "unavailable"
    assert res["individualScores"]["forwardPeBelowThreshold"] is None
    assert res["calculationStatus"] == "partial" and res["scoreComplete"] is False
    assert res["totalScore"] == 2
    assert res["technicalScore"]["score"] == 2 and res["fundamentalScore"]["score"] is None
    assert res["fundamentalScore"]["evaluatedConditions"] == 0


def test_scanner_isolates_failures_per_symbol(env):
    env.stocks.update({"GOOD": (zigzag_up(), 12.0, 0.4), "BOOM": RuntimeError("token=abc123"),
                       "EMPTY": (None, None, None)})
    r = scan_get(env, ["GOOD", "BOOM", "EMPTY"])
    assert r.status_code == 200
    by = {x["symbol"]: x for x in r.json()["data"]["results"]}
    assert by["GOOD"]["totalScore"] == 4
    assert by["BOOM"]["calculationStatus"] == "error" and by["BOOM"]["error"]
    assert "abc123" not in r.text
    assert by["EMPTY"]["calculationStatus"] == "unavailable"
    s = r.json()["data"]["summary"]
    assert (s["requested"], s["complete"], s["error"], s["unavailable"]) == (3, 1, 1, 1)
    assert "could not be scored" in r.json()["message"]
    # unscored stocks are listed last with no rank
    assert r.json()["data"]["results"][0]["symbol"] == "GOOD"
    assert by["BOOM"]["rank"] is None and by["BOOM"]["classification"] == "unscored"


@pytest.mark.parametrize("query", [
    "ma_period=1", "rsi_opportunity_threshold=75", "forward_pe_threshold=-5", "rsi_period=x",
    "min_score=5", "limit=0", "limit=501", "offset=-1", "sort=bogus",
])
def test_scanner_query_validation_returns_422_envelope(env, query):
    r = scan_get(env, ["AAPL"], query)
    assert r.status_code == 422
    assert r.json()["success"] is False and r.json()["data"] is None
    assert env.calls["stock"] == 0


def test_scanner_cache_namespace_and_reuse(env):
    env.stocks["AAPL"] = (zigzag_up(), 12.0, 0.4)
    scan_get(env, ["AAPL"])
    scan_get(env, ["AAPL"])
    assert env.calls["stock"] == 1
    assert env.cache.sets and all(k.startswith("tw:set3:scanner:quantitative") for k in env.cache.sets)
    assert any(k.startswith("tw:set3:scanner:quantitative_universe:SP500:") for k in env.cache.sets)
    assert not any(k.startswith("tw:v") for k in env.cache.sets + env.cache.gets)
    scan_get(env, ["AAPL"], "forward_pe_threshold=11")
    assert env.calls["stock"] == 2  # different parameters -> different key


def test_use_cache_false_bypasses_the_cache(env):
    env.stocks["AAPL"] = (zigzag_up(), 12.0, 0.4)
    scan_get(env, ["AAPL"], "use_cache=false")
    scan_get(env, ["AAPL"], "use_cache=false")
    assert env.calls["stock"] == 2 and not env.cache.sets


def test_scanner_survives_redis_failure(env):
    env.monkeypatch.setattr(scanner_cache, "cache", FakeCache(broken=True))
    env.stocks["AAPL"] = (zigzag_up(), 12.0, 0.4)
    assert scan_get(env, ["AAPL"]).json()["data"]["results"][0]["totalScore"] == 4


# ---- ranking, filters, pagination ---------------------------------------------


def _mixed_universe(env):
    env.stocks.update({
        "AAA": (zigzag_up(), 12.0, 0.4),   # 4
        "BBB": (zigzag_up(), 12.0, 0.4),   # 4 (ties with AAA)
        "CCC": (zigzag_up(), 50.0, 0.4),   # 3
        "DDD": (zigzag_up(), None, None),  # 2, incomplete
    })
    return ["DDD", "CCC", "BBB", "AAA"]


def test_results_are_ranked_by_total_score_with_shared_ranks_for_ties(env):
    r = scan_get(env, _mixed_universe(env))
    rows = [(x["symbol"], x["totalScore"], x["rank"]) for x in r.json()["data"]["results"]]
    assert rows == [("AAA", 4, 1), ("BBB", 4, 1), ("CCC", 3, 3), ("DDD", 2, 4)]
    assert r.json()["data"]["summary"]["scoreDistribution"]["4"] == 2


def test_filters_and_symbol_sort(env):
    symbols = _mixed_universe(env)
    d = scan_get(env, symbols, "min_score=3").json()["data"]
    assert [x["symbol"] for x in d["results"]] == ["AAA", "BBB", "CCC"]
    assert d["pagination"]["total"] == 3
    d = scan_get(env, symbols, "only_complete=true").json()["data"]
    assert {x["symbol"] for x in d["results"]} == {"AAA", "BBB", "CCC"}
    d = scan_get(env, symbols, "sort=symbol").json()["data"]
    assert [x["symbol"] for x in d["results"]] == ["AAA", "BBB", "CCC", "DDD"]
    assert d["filtersApplied"]["sort"] == "symbol"
    # ranks are global (computed before filtering), not per page
    d = scan_get(env, symbols, "min_score=3").json()["data"]
    assert [x["rank"] for x in d["results"]] == [1, 1, 3]


def test_sector_filter(env):
    env.stocks["AAA"] = (zigzag_up(), 12.0, 0.4)
    d = scan_get(env, ["AAA"], "sector=technology", sector="Technology").json()["data"]
    assert d["pagination"]["total"] == 1
    d = scan_get(env, ["AAA"], "sector=energy", sector="Technology").json()["data"]
    assert d["pagination"]["total"] == 0 and d["results"] == []


def test_pagination(env):
    symbols = _mixed_universe(env)
    d = scan_get(env, symbols, "limit=2&offset=0").json()["data"]
    assert [x["symbol"] for x in d["results"]] == ["AAA", "BBB"]
    assert d["pagination"] == {"total": 4, "limit": 2, "offset": 0, "returned": 2, "hasMore": True}
    d = scan_get(env, symbols, "limit=2&offset=2").json()["data"]
    assert [x["symbol"] for x in d["results"]] == ["CCC", "DDD"]
    assert d["pagination"]["hasMore"] is False
    d = scan_get(env, symbols, "limit=2&offset=10").json()["data"]
    assert d["results"] == [] and d["pagination"]["total"] == 4


def test_more_than_100_stocks_are_scanned(env):
    """The old POST was capped at 100 symbols; the automatic universe scan is not."""
    symbols = [f"S{i:03d}" for i in range(130)]
    for s in symbols:
        env.stocks[s] = (zigzag_up(), 12.0, 0.4)
    d = scan_get(env, symbols, "limit=500").json()["data"]
    assert d["summary"]["requested"] == 130 and d["pagination"]["total"] == 130
    assert env.calls["stock"] == 130


# ---- universe handling -----------------------------------------------------------


def test_unknown_universe_is_404(env):
    r = env.get(S + "?universe=nope")
    assert r.status_code == 404 and "Unknown universe" in r.json()["message"]


def test_empty_universe_is_503_with_clear_message(env):
    _patch_universe(env, [])
    r = env.get(S)
    assert r.status_code == 503 and "not been ingested" in r.json()["message"]


# ===========================================================================
# Existing application unchanged
# ===========================================================================


def test_only_additive_routes_were_added_to_the_application():
    import app.main as main
    from tests.unit.test_valuation_strategies import ORIGINAL_ROUTES

    current = {(m.upper(), p) for p, v in main.app.openapi()["paths"].items() for m in v}
    assert ORIGINAL_ROUTES <= current, "an original route disappeared"
    added = current - ORIGINAL_ROUTES
    assert added == {
        ("GET", "/api/scanners/stocks"),  # shared stock-universe listing
        ("GET", "/api/scanners/stocks/{symbol}"),  # single-stock details
        ("GET", "/api/etfs/{symbol}/strategies/technical_set3"),
        ("GET", "/api/etfs/{symbol}/strategies/quantitative_set3"),
        ("GET", "/api/etfs/{symbol}/strategies/regime_set3"),
        ("GET", "/api/etfs/{symbol}/strategies/calendar_set3"),
        ("GET", "/api/etfs/{symbol}/strategies/portfolio_set3"),
        # Stock Scanner / Quantitative Set 3 (composite scoring + dividend screener): the former
        # POST /api/scanners/quantitative_set3 was migrated to GET on the same path
        ("GET", "/api/scanners/quantitative_set3"),
        # Stock Analytics -> Predictive Analytics (Linear Regression)
        ("GET", "/api/stocks/{symbol}/predictive/linear-regression"),
        ("GET", "/api/stocks/predictive/linear-regression"),  # all stocks of a universe
        # Stock Analytics -> Predictive Analytics (DCT-MFRFNN / VMD-MFRFNN, whole universe)
        ("POST", "/api/stocks/predictive/dct-vmd"),
        # Stock Scanner / Technical Set 3 (Daily Price Momentum, Moving Average Crossover)
        ("GET", "/api/scanners/technical_set3"),
    }
    # the only POST route added since the original application is the DCT-VMD predictive endpoint
    assert {r for r in current if r[0] == "POST"} - {r for r in ORIGINAL_ROUTES if r[0] == "POST"} == {
        ("POST", "/api/stocks/predictive/dct-vmd")}


def test_existing_strategies_endpoint_is_still_served_by_the_original_router():
    import app.main as main

    routes = [r for r in main.app.routes
              if getattr(r, "path", "") == "/api/etfs/{symbol}/strategies"]
    assert len(routes) == 1 and routes[0].methods == {"GET"}
    assert routes[0].endpoint.__module__ == "app.routers.strategy"


def test_new_quantitative_route_takes_precedence_over_the_registry_route():
    import app.main as main

    matches = [r for r in main.app.routes
               if getattr(r, "path", "") == "/api/etfs/{symbol}/strategies/quantitative_set3"]
    assert [r.endpoint.__module__ for r in matches] == [
        "app.routers.strategies_set3", "app.routers.strategy_set3"]


def test_existing_cache_prefixes_are_untouched_by_set3_modules():
    import inspect

    for mod in (strat_cache, scanner_cache):
        src = inspect.getsource(mod)
        assert "delete_prefix" not in src and "scan_iter" not in src and "tw:v" not in src.replace("tw:v*", "")


# ===========================================================================
# Article-based strategies appended to the existing Set 3 architecture
#   rsi_macd_strategy                  -> GET .../technical_set3
#   bayesian_return_risk_model         -> GET .../quantitative_set3  (bayes_* params)
#   statistical_control_chart_strategy -> GET .../quantitative_set3  (spc_* params)
# ===========================================================================

import json  # noqa: E402
import math  # noqa: E402

from app.schemas.strategy_set3 import (  # noqa: E402
    BayesianParams,
    BayesianReturnRiskResult,
    ControlChartParams,
    ControlChartResult,
    RsiMacdParams,
    RsiMacdResult,
)
from app.strategies.set_3_strategies import CATEGORY_REGISTRIES  # noqa: E402
from app.strategies.set_3_strategies import quantitative as quant  # noqa: E402
from app.strategies.set_3_strategies import technical as tech  # noqa: E402
from app.strategies.set_3_strategies.common import (  # noqa: E402
    Set3Context,
    Set3StrategyUnavailable,
    prices_to_frame,
)
from app.strategies.set_3_strategies.services import calculation_service as calc  # noqa: E402

TECH = "/api/etfs/VOO/strategies/technical_set3"


def ohlcv_rows(close, open_=None, volume=None, start=datetime.date(2015, 1, 5)):
    close = np.asarray(close, dtype=float)
    n = len(close)
    open_ = close if open_ is None else np.asarray(open_, dtype=float)
    volume = np.full(n, 1000) if volume is None else np.asarray(volume)
    dates = pd.bdate_range(start, periods=n)
    return [
        types.SimpleNamespace(date=d.date(), open=float(o), high=float(max(o, c)), low=float(min(o, c)),
                              close=float(c), adjusted_close=float(c), volume=int(v))
        for d, o, c, v in zip(dates, open_, close, volume, strict=True)
    ]


def frame_of(close, **kw):
    return prices_to_frame(ohlcv_rows(close, **kw))


def ctx_of(frame, params=None, symbol="VOO"):
    return Set3Context(symbol=symbol, prices=frame, params=params)


def random_walk(n=1500, seed=1, drift=0.0003, vol=0.01, base=100.0):
    r = np.random.default_rng(seed).normal(drift, vol, n)
    return base * np.exp(np.cumsum(r))


def setup_world(n=2500, seed=11, effect=None, setup_prob=0.06):
    """Daily OHLCV where ~setup_prob of days gap up on high volume. ``effect`` = mean
    next-day return (%) planted after a setup day (None = no planted effect)."""
    rng = np.random.default_rng(seed)
    gap_day = rng.random(n) < setup_prob
    gap_day[:25] = False
    ret = rng.normal(0.0003, 0.008, n)  # close-to-close return of day t
    if effect is not None:
        ret[1:] = np.where(gap_day[:-1], rng.normal(effect / 100.0, 0.004, n - 1), ret[1:])
    close = 100.0 * np.cumprod(1.0 + ret)
    prev = np.r_[close[0], close[:-1]]
    open_ = prev * (1.0 + np.where(gap_day, rng.uniform(0.006, 0.02, n), rng.normal(0, 0.002, n)))
    vol = np.where(gap_day, 3000, 1000) * rng.uniform(0.9, 1.1, n)
    return close, open_, vol, gap_day


# ---------------------------------------------------------------------------
# Architecture: strategies live in the EXISTING category registries
# ---------------------------------------------------------------------------


def test_new_strategies_are_registered_in_the_existing_set3_category_registries():
    assert list(CATEGORY_REGISTRIES["technical"]) == [RSI_MACD_ID, "moving_average_cross", "market_profile"]
    assert list(CATEGORY_REGISTRIES["quantitative"]) == [RAND_ID, BAYES_ID, SPC_ID]
    assert CATEGORY_REGISTRIES["technical"][RSI_MACD_ID].category == "technical"
    assert CATEGORY_REGISTRIES["quantitative"][BAYES_ID].category == "quantitative"
    assert CATEGORY_REGISTRIES["quantitative"][SPC_ID].category == "quantitative"
    for cat in ("regime", "calendar", "portfolio"):
        assert CATEGORY_REGISTRIES[cat] == {}


def test_prices_to_frame_carries_ohlc_and_still_works_for_rows_without_them():
    full = prices_to_frame(ohlcv_rows([10, 11, 12], open_=[9.5, 10.5, 11.5]))
    assert list(full["open"]) == [9.5, 10.5, 11.5] and {"price", "close", "volume"} <= set(full)
    legacy = prices_to_frame(make_rows(5))  # rows with no open/high/low attributes
    assert legacy["open"].isna().all() and len(legacy) == 5
    assert list(prices_to_frame([]).columns) == ["price", "close", "volume", "open", "high", "low"]


# ---------------------------------------------------------------------------
# Numerics: Student-t helpers (reference values computed independently with scipy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("x,df,cdf", [(2.0, 10, 0.9633059826146299), (-1.3, 4.5, 0.128098043972017),
                                      (0.35, 57, 0.636185652089367), (6.0, 3, 0.9953636425538577)])
def test_student_t_cdf_reference_values(x, df, cdf):
    assert calc.student_t_cdf(x, df) == pytest.approx(cdf, abs=1e-9)


@pytest.mark.parametrize("p,df,q", [(0.975, 10, 2.228138851986274), (0.975, 5, 2.5705818356363146),
                                    (0.05, 57, -1.6720288884609527), (0.999, 4, 7.173182219782307)])
def test_student_t_ppf_reference_values(p, df, q):
    assert calc.student_t_ppf(p, df) == pytest.approx(q, rel=1e-6)


def test_student_t_helpers_are_mutually_consistent():
    for df in (3, 7.5, 40):
        for p in (0.01, 0.2, 0.5, 0.8, 0.99):
            assert calc.student_t_cdf(calc.student_t_ppf(p, df), df) == pytest.approx(p, abs=1e-10)
        xs = np.linspace(-80, 80, 400_001)
        pdf = np.array([calc.student_t_pdf(v, df) for v in xs[::40]])
        assert np.trapezoid(pdf, xs[::40]) == pytest.approx(1.0, abs=2e-3)
    # expected shortfall closed form vs numerical integration of the density
    for df in (5, 12, 40):
        a = 0.05
        q = calc.student_t_ppf(a, df)
        grid = -np.geomspace(-q, 1e6, 200_001)[::-1]  # log-spaced, from -1e6 up to q
        dens = np.array([calc.student_t_pdf(v, df) for v in grid])
        assert calc.student_t_lower_tail_mean(a, df) == pytest.approx(
            np.trapezoid(grid * dens, grid) / a, rel=1e-4)
    with pytest.raises(ValueError):
        calc.student_t_lower_tail_mean(0.05, 1.0)


# ---------------------------------------------------------------------------
# RSI-MACD (technical)
# ---------------------------------------------------------------------------


def test_rsi_matches_an_independent_wilder_recursion_and_known_limits():
    close = random_walk(300, seed=5)
    got = tech._wilder_rsi(pd.Series(close), 14).to_numpy()
    avg_g = avg_l = None
    ref = np.full(len(close), np.nan)
    for i in range(1, len(close)):
        ch = close[i] - close[i - 1]
        g, l = max(ch, 0.0), max(-ch, 0.0)
        if avg_g is None:
            avg_g, avg_l = g, l
        else:
            avg_g, avg_l = (avg_g * 13 + g) / 14, (avg_l * 13 + l) / 14
        if i >= 14:
            ref[i] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    assert np.isnan(got[:14]).all()
    assert np.allclose(got[14:], ref[14:], atol=1e-9)
    assert (tech._wilder_rsi(pd.Series(np.arange(1.0, 60.0)), 14).dropna() == 100.0).all()
    assert (tech._wilder_rsi(pd.Series(np.full(60, 5.0)), 14).dropna() == 50.0).all()
    assert tech._wilder_rsi(pd.Series(np.linspace(100, 20, 80)), 14).dropna().iloc[-1] < 1.0


def test_macd_matches_manual_ema_recursion():
    close = random_walk(200, seed=6)
    macd, sig, hist = tech._macd(pd.Series(close), 12, 26, 9)

    def ema(x, span):
        a, out, cur = 2 / (span + 1), [], x[0]
        for v in x:
            cur = a * v + (1 - a) * cur
            out.append(cur)
        return np.array(out)

    ref = ema(close, 12) - ema(close, 26)
    assert np.allclose(macd.to_numpy()[26:], ref[26:], atol=1e-9)
    assert np.allclose(hist.dropna().to_numpy(), (macd - sig).dropna().to_numpy())
    assert macd.isna().sum() == 25  # slow EMA needs 26 observations


def _decelerating_decline():
    rate = np.r_[np.full(40, 0.02), np.full(40, 0.002)]
    return 100 * np.exp(-np.cumsum(np.r_[np.zeros(30), rate]))


def _decelerating_rise():
    rate = np.r_[np.full(40, 0.02), np.full(40, 0.002)]
    return 100 * np.exp(np.cumsum(np.r_[np.zeros(30), rate]))


def test_rsi_macd_buy_rule_fires_only_when_both_conditions_hold():
    res = tech.compute_rsi_macd_strategy(ctx_of(frame_of(_decelerating_decline())))
    m = RsiMacdResult.model_validate(res)
    assert m.summary.buy_signal_bars > 0 and m.summary.sell_signal_bars == 0
    assert m.signals and all(e.signal == "buy" for e in m.signals)
    for e in m.signals:  # every reported buy satisfies BOTH rules
        assert e.rsi < 30 and e.macd > e.macd_signal
    flagged = [c for c in m.chart_data if c.signal == "buy"]
    assert flagged and all(c.rsi < 30 and c.macd > c.macd_signal for c in flagged)
    # and every bar satisfying both conditions was flagged (no missed signals)
    both = [c for c in m.chart_data if None not in (c.rsi, c.macd, c.macd_signal)
            and c.rsi < 30 and c.macd > c.macd_signal]
    assert len(both) == len(flagged)


def test_rsi_macd_sell_rule_fires_only_when_both_conditions_hold():
    m = RsiMacdResult.model_validate(tech.compute_rsi_macd_strategy(ctx_of(frame_of(_decelerating_rise()))))
    assert m.summary.sell_signal_bars > 0 and m.summary.buy_signal_bars == 0
    for e in m.signals:
        assert e.signal == "sell" and e.rsi > 70 and e.macd < e.macd_signal


def test_rsi_macd_no_signal_when_only_one_condition_holds():
    # steady decline: RSI is far below 30 but MACD stays below its signal line
    close = 100 * np.exp(-np.cumsum(np.r_[np.zeros(40), np.full(60, 0.01)]))
    m = RsiMacdResult.model_validate(tech.compute_rsi_macd_strategy(ctx_of(frame_of(close))))
    full = [c for c in m.chart_data if None not in (c.rsi, c.macd, c.macd_signal)]
    for c in full:  # the flag is exactly "both conditions" - never RSI alone, never MACD alone
        assert (c.signal == "buy") == (c.rsi < 30 and c.macd > c.macd_signal)
        assert (c.signal == "sell") == (c.rsi > 70 and c.macd < c.macd_signal)
    rsi_only = [c for c in full if c.rsi < 30 and c.macd <= c.macd_signal]
    macd_only = [c for c in full if c.rsi >= 30 and c.macd > c.macd_signal]
    assert rsi_only and all(c.signal is None for c in rsi_only)
    assert all(c.signal is None for c in macd_only)
    cur = m.current
    assert cur.signal == ("buy" if (cur.rsi < 30 and cur.macd > cur.macd_signal) else "none")
    assert [c.met for c in cur.buy_conditions] == [cur.rsi < 30, cur.macd > cur.macd_signal]


def test_rsi_macd_custom_thresholds_and_periods_change_the_result():
    f = frame_of(_decelerating_decline())
    wide = RsiMacdResult.model_validate(tech.compute_rsi_macd_strategy(
        ctx_of(f, RsiMacdParams(rsi_oversold=45, rsi_overbought=55, rsi_period=7, macd_fast=5, macd_slow=15, macd_signal=4))))
    default = RsiMacdResult.model_validate(tech.compute_rsi_macd_strategy(ctx_of(f)))
    assert wide.parameters.rsi_period == 7 and wide.parameters.macd_slow == 15
    assert wide.summary.buy_signal_bars != default.summary.buy_signal_bars
    assert wide.rules.buy.startswith("RSI(7) < 45")


def test_rsi_macd_uses_no_future_data():
    close = random_walk(700, seed=9)
    full = RsiMacdResult.model_validate(tech.compute_rsi_macd_strategy(
        ctx_of(frame_of(close), RsiMacdParams(series_points=5000))))
    cut = RsiMacdResult.model_validate(tech.compute_rsi_macd_strategy(
        ctx_of(frame_of(close[:500]), RsiMacdParams(series_points=5000))))
    by_date = {c.date: c for c in full.chart_data}
    for c in cut.chart_data:
        o = by_date[c.date]
        assert (c.rsi, c.macd, c.macd_signal, c.signal) == (o.rsi, o.macd, o.macd_signal, o.signal)


def test_rsi_macd_response_shape_is_visualisation_ready_and_makes_no_return_claim():
    res = tech.compute_rsi_macd_strategy(ctx_of(frame_of(random_walk(900, seed=2))))
    m = RsiMacdResult.model_validate(res)
    assert m.category == "technical" and m.strategy_id == RSI_MACD_ID
    assert len(m.chart_data) == 250 and m.current.rsi_state in ("oversold", "overbought", "neutral")
    assert {o.horizon_bars for o in m.historical_outcomes} == {5, 10, 20}
    assert m.assumptions and m.limitations and m.interpretation.disclaimer
    text = json.dumps(res)
    assert text.count("270%") == 1  # the unverified article claim appears once, only as a disclaimer
    assert [x for x in m.limitations if "270%" in x][0].lower().count("unverified") == 1
    assert "not reproduced" in [x for x in m.limitations if "270%" in x][0]
    assert json.dumps(res, allow_nan=False)  # no NaN / inf leaks into JSON


def test_rsi_macd_unavailable_with_short_history_and_invalid_params_rejected():
    with pytest.raises(Set3StrategyUnavailable, match="at least"):
        tech.compute_rsi_macd_strategy(ctx_of(frame_of(random_walk(40))))
    with pytest.raises(ValueError, match="macd_fast must be smaller"):
        RsiMacdParams(macd_fast=26, macd_slow=26)
    for bad in ({"rsi_oversold": 55.0}, {"rsi_overbought": 45.0}, {"rsi_period": 1}, {"macd_signal": 1},
                {"series_points": 5}):
        with pytest.raises(ValueError):
            RsiMacdParams(**bad)


def test_rsi_macd_missing_ohlc_columns_do_not_matter():
    m = RsiMacdResult.model_validate(tech.compute_rsi_macd_strategy(ctx_of(prices_to_frame(make_rows(400)))))
    assert m.summary.bars_evaluated > 300


# ---------------------------------------------------------------------------
# Bayesian return & risk model (quantitative)
# ---------------------------------------------------------------------------


def test_nig_posterior_matches_hand_calculation():
    post = quant._nig_posterior(np.array([1.0, 2.0, 3.0, 4.0]), mu0=0.0, kappa0=1.0, nu0=4.0, sigma0=1.0)
    # kappa_n=5, mu_n=4*2.5/5=2, nu_n=8, nu_n*s_n^2 = 4*1 + 5 + (1*4/5)*2.5^2 = 14
    assert post["kn"] == 5 and post["nun"] == 8
    assert post["mun"] == pytest.approx(2.0) and post["sn2"] == pytest.approx(14 / 8)
    posterior, predictive = quant._posterior_blocks(post, loss_threshold=1.0)
    assert predictive["scale_pct"] == pytest.approx(math.sqrt(1.75 * (1 + 1 / 5)), abs=1e-4)
    assert predictive["std_pct"] == pytest.approx(math.sqrt(1.75 * 1.2) * math.sqrt(8 / 6), abs=1e-4)
    assert posterior["sigma_pct"] == pytest.approx(math.sqrt(8 * 1.75 / 6), abs=1e-4)
    assert predictive["prob_gain"] + predictive["prob_loss"] == pytest.approx(1.0, abs=2e-4)
    assert predictive["p50_pct"] == predictive["location_pct"] == pytest.approx(2.0)
    assert predictive["p05_pct"] < predictive["p25_pct"] < predictive["p50_pct"] < predictive["p75_pct"] < predictive["p95_pct"]
    # VaR / ES are the negated tail location / tail mean of the predictive Student-t
    assert predictive["var95_pct"] == pytest.approx(-predictive["p05_pct"], abs=1e-3)
    assert predictive["es95_pct"] > predictive["var95_pct"]


def test_posterior_predictive_matches_a_brute_force_simulation_of_the_generative_model():
    x = np.array([0.4, -0.2, 1.1, 0.7, 0.2, -0.5, 0.9, 0.3])
    mu0, kappa0, nu0, sigma0 = 0.1, 2.0, 5.0, 0.8
    post = quant._nig_posterior(x, mu0, kappa0, nu0, sigma0)
    _, pred = quant._posterior_blocks(post, loss_threshold=0.5)
    # brute force: sample the PRIOR, keep only draws that reproduce the data via importance weights
    rng = np.random.default_rng(0)
    m = 2_000_000
    s2 = 1.0 / rng.gamma(nu0 / 2, 2.0 / (nu0 * sigma0**2), m)
    mu = mu0 + np.sqrt(s2 / kappa0) * rng.standard_normal(m)
    loglik = (-0.5 * len(x) * np.log(2 * np.pi * s2)
              - 0.5 * ((x[:, None] - mu[None, :]) ** 2).sum(axis=0) / s2)
    w = np.exp(loglik - loglik.max())
    w /= w.sum()
    new = mu + np.sqrt(s2) * rng.standard_normal(m)  # one future outcome per prior draw
    order = np.argsort(new)
    cdf = np.cumsum(w[order])
    q = lambda p: float(new[order][np.searchsorted(cdf, p)])  # noqa: E731
    assert pred["p05_pct"] == pytest.approx(q(0.05), abs=0.06)
    assert pred["p50_pct"] == pytest.approx(q(0.5), abs=0.04)
    assert pred["p95_pct"] == pytest.approx(q(0.95), abs=0.06)
    assert pred["prob_gain"] == pytest.approx(float(w[new > 0].sum()), abs=0.02)


def test_posterior_shrinks_toward_the_prior_for_small_samples_and_to_the_data_for_large():
    small = quant._nig_posterior(np.array([2.0, 2.0, 2.0]), 0.0, 1.0, 4.0, 1.0)
    large = quant._nig_posterior(np.full(1000, 2.0), 0.0, 1.0, 4.0, 1.0)
    assert 0 < small["mun"] < 2.0 and large["mun"] == pytest.approx(2.0, abs=0.01)
    strong = quant._nig_posterior(np.array([2.0, 2.0, 2.0]), 0.0, 50.0, 4.0, 1.0)
    assert strong["mun"] < small["mun"]


def test_non_overlapping_selection_keeps_independent_windows():
    sel = quant._select_non_overlapping(np.array([0, 1, 2, 5, 6, 12, 13]), 5)
    assert list(sel) == [0, 5, 12]
    assert list(quant._select_non_overlapping(np.array([3, 4, 5]), 1)) == [3, 4, 5]


def _bayes(world, params=None):
    close, open_, vol, _ = world
    return BayesianReturnRiskResult.model_validate(
        quant.compute_bayesian_return_risk_model(ctx_of(frame_of(close, open_=open_, volume=vol), params)))


def test_bayesian_recovers_a_planted_setup_effect_and_reports_kelly_with_safeguards():
    m = _bayes(setup_world(effect=1.0), BayesianParams(min_setup_observations=20))
    assert m.calculation_status == "ok" and m.conditional is not None
    cp, bp = m.conditional.posterior, m.baseline.posterior
    assert cp.mean_pct == pytest.approx(1.0, abs=0.15)  # planted +1 % next-day mean
    assert cp.mean_lower90_pct > 0.5 and cp.prob_mean_positive > 0.99
    assert abs(bp.mean_pct) < 0.2  # baseline has no such effect
    assert m.comparison.prob_setup_mean_exceeds_baseline > 0.99
    assert m.comparison.mean_difference_lower90_pct > 0
    k = m.kelly
    assert k.applicable and k.full_kelly_fraction > 1 and 0 < k.uncertainty_adjusted_fraction <= k.cap == 1.0
    assert k.posterior_p05 <= k.posterior_p50 <= k.posterior_p95 and k.safeguards
    assert m.interpretation.classification == "setup_sample_adequate"


def test_bayesian_null_world_gives_no_confident_edge():
    m = _bayes(setup_world(effect=None, seed=21))
    assert m.conditional.posterior.prob_mean_positive < 0.99
    assert abs(m.conditional.posterior.mean_pct - m.baseline.posterior.mean_pct) < 0.4


def test_bayesian_events_use_only_the_outcome_after_the_setup_day_close():
    close, open_, vol, _ = setup_world(effect=0.5, seed=4)
    m = _bayes((close, open_, vol, None), BayesianParams(max_events=500))
    dates = list(pd.bdate_range(datetime.date(2015, 1, 5), periods=len(close)))
    pos = {d.date().isoformat(): i for i, d in enumerate(dates)}
    assert m.recent_events
    for e in m.recent_events:
        t = pos[e.date]
        assert e.forward_return_pct == pytest.approx((close[t + 1] / close[t] - 1) * 100, abs=1e-3)
        assert e.gap_pct >= 0.5 and e.relative_volume >= 1.5
        assert e.gap_pct == pytest.approx((open_[t] / close[t - 1] - 1) * 100, abs=1e-2)


def test_bayesian_multi_day_horizon_uses_non_overlapping_outcomes():
    close, open_, vol, _ = setup_world(effect=None, seed=8)
    m = _bayes((close, open_, vol, None), BayesianParams(horizon_days=5, max_events=500))
    dates = list(pd.bdate_range(datetime.date(2015, 1, 5), periods=len(close)))
    pos = [dates.index(pd.Timestamp(e.date)) for e in m.recent_events]
    assert all(b - a >= 5 for a, b in zip(pos, pos[1:], strict=False))
    assert m.baseline.sample.observations <= len(close) // 5 + 1
    assert m.setup.horizon_days == 5 and "t+5" in m.setup.outcome_definition


def test_bayesian_is_reproducible_and_seed_only_affects_the_monte_carlo_parts():
    world = setup_world(effect=1.0, seed=3)
    a, b = _bayes(world), _bayes(world)
    assert a.model_dump() == b.model_dump()
    c = _bayes(world, BayesianParams(seed=7))
    assert c.conditional.posterior == a.conditional.posterior  # analytic: seed-independent
    assert c.conditional.predictive == a.conditional.predictive
    assert c.comparison.prob_setup_mean_exceeds_baseline != a.comparison.prob_setup_mean_exceeds_baseline or \
        c.comparison.mean_difference_median_pct != a.comparison.mean_difference_median_pct
    assert a.parameters.reproducible and a.parameters.seed == 42


def test_bayesian_small_setup_sample_is_flagged_and_kelly_withheld():
    m = _bayes(setup_world(effect=1.0, seed=5, setup_prob=0.004))
    n = m.conditional.sample.observations
    assert 0 <= n < 20 and not m.conditional.sample_adequate
    assert m.kelly.applicable is False and m.kelly.reason
    assert any("prior" in w or "Only" in w for w in m.warnings)
    assert m.interpretation.classification == (
        "setup_sample_insufficient" if m.conditional.posterior else "setup_unavailable")


def test_bayesian_kelly_is_withheld_for_a_negative_edge_and_capped_otherwise():
    neg = _bayes(setup_world(effect=-1.0, seed=6))
    assert neg.kelly.applicable is False and "not positive" in neg.kelly.reason
    capped = _bayes(setup_world(effect=1.0, seed=6), BayesianParams(kelly_cap=0.25, kelly_fraction_multiplier=1.0))
    assert capped.kelly.uncertainty_adjusted_fraction <= 0.25


def test_bayesian_without_open_prices_returns_partial_with_baseline_only():
    close = random_walk(800, seed=3)
    m = BayesianReturnRiskResult.model_validate(
        quant.compute_bayesian_return_risk_model(ctx_of(prices_to_frame(make_rows(800)))))
    assert m.calculation_status == "partial" and m.conditional is None and m.kelly.applicable is False
    assert m.baseline.posterior is not None and m.current.setup_active is None
    assert any("could not be evaluated" in w for w in m.warnings)
    assert close is not None


def test_bayesian_distribution_chart_series_are_valid_densities():
    m = _bayes(setup_world(effect=1.0, seed=2))
    xs = np.array([p.x for p in m.predictive_pdf_chart])
    for attr in ("baseline", "setup"):
        ys = np.array([getattr(p, attr) for p in m.predictive_pdf_chart])
        assert np.all(ys >= 0) and np.trapezoid(ys, xs) == pytest.approx(1.0, abs=0.03)
    mx = np.array([p.x for p in m.mean_posterior_pdf_chart])
    assert np.trapezoid([p.baseline for p in m.mean_posterior_pdf_chart], mx) == pytest.approx(1.0, abs=0.03)
    hist = m.empirical_histogram
    assert sum((b.baseline_density) * (b.x_end - b.x_start) for b in hist) <= 1.0 + 1e-6


def test_bayesian_states_that_orb_is_not_implemented_and_separates_assumptions():
    m = _bayes(setup_world(effect=1.0, seed=2))
    assert any("Opening Range Breakout" in s and "NOT implemented" in s for s in m.limitations)
    assert m.assumptions and m.baseline.prior.scale_source.startswith("Empirical Bayes")
    assert "not an order" in m.kelly.safeguards[0].lower()
    assert m.category == "quantitative"
    assert not any(w in json.dumps(m.model_dump()).lower() for w in ('"buy"', '"sell"', '"hold"'))


def test_bayesian_unavailable_for_short_history_and_invalid_params_rejected():
    with pytest.raises(Set3StrategyUnavailable, match="at least"):
        quant.compute_bayesian_return_risk_model(ctx_of(frame_of(random_walk(40))))
    flat = ctx_of(frame_of(np.full(400, 100.0)))
    with pytest.raises(Set3StrategyUnavailable, match="no variation"):
        quant.compute_bayesian_return_risk_model(flat)
    for bad in ({"prior_dof": 2.0}, {"kelly_cap": 1.5}, {"horizon_days": 0}, {"setup_direction": "sideways"}):
        with pytest.raises(ValueError):
            BayesianParams(**bad)


def test_bayesian_ignores_implausible_gaps_as_data_errors():
    close, open_, vol, _ = setup_world(effect=None, seed=12)
    open_ = open_.copy()
    open_[500] = close[499] * 3.0  # a 200 % "gap": split / bad tick
    m = _bayes((close, open_, vol, None))
    assert any("ignored as probable data errors" in w for w in m.warnings)
    assert all(e.date != str(pd.bdate_range(datetime.date(2015, 1, 5), periods=len(close))[500].date())
               for e in m.recent_events)


# ---------------------------------------------------------------------------
# Statistical control chart (quantitative)
# ---------------------------------------------------------------------------


def _flags(z, x=None):
    z = np.asarray(z, dtype=float)
    x = z if x is None else np.asarray(x, dtype=float)
    f = quant._spc_rule_flags(x, z)
    return {r: (v["pos"] | v["neg"] | v["neutral"]) for r, v in f.items()}, f


def test_rule1_is_a_strict_three_sigma_test_on_either_side():
    fl, raw = _flags([0, 3.0, -3.0, 3.01, -3.5, 0])
    assert list(np.flatnonzero(fl[1])) == [3, 4]
    assert raw[1]["pos"][3] and raw[1]["neg"][4]


def test_rule2_needs_nine_consecutive_points_on_one_side():
    assert list(np.flatnonzero(_flags([1.0] * 8)[0][2])) == []
    assert list(np.flatnonzero(_flags([0.2] * 9)[0][2])) == [8]
    assert list(np.flatnonzero(_flags([0.2] * 11)[0][2])) == [8, 9, 10]  # keeps firing while the run continues
    assert list(np.flatnonzero(_flags([0.2] * 4 + [0.0] + [0.2] * 8)[0][2])) == []  # a point on the line breaks the run
    assert list(np.flatnonzero(_flags([0.2] * 4 + [-0.2] + [0.2] * 8)[0][2])) == []
    assert _flags([-0.3] * 9)[1][2]["neg"][8]


def test_rule3_needs_six_points_steadily_increasing_or_decreasing():
    z = [0.1 * i for i in range(6)]
    assert list(np.flatnonzero(_flags(z)[0][3])) == [5]  # 6 points = 5 increases
    assert list(np.flatnonzero(_flags(z[:5])[0][3])) == []
    assert list(np.flatnonzero(_flags([0.1, 0.2, 0.3, 0.3, 0.4, 0.5])[0][3])) == []  # a tie breaks "steadily"
    f = _flags([0.5 - 0.1 * i for i in range(6)])[1][3]
    assert f["neg"][5] and not f["pos"][5]
    assert f["pos"].sum() == 0


def test_rule4_needs_fourteen_points_alternating():
    alt = [0.5 if i % 2 == 0 else -0.5 for i in range(14)]
    assert list(np.flatnonzero(_flags(alt)[0][4])) == [13]
    assert list(np.flatnonzero(_flags(alt[:13])[0][4])) == []
    broken = alt[:7] + [alt[6]] + alt[8:]
    assert list(np.flatnonzero(_flags(broken)[0][4])) == []
    assert _flags(alt)[1][4]["neutral"][13]


def test_rule5_is_two_of_three_beyond_two_sigma_on_the_same_side_ending_at_the_current_point():
    pad = [0.0] * 3  # a full 3-point window needs history
    assert list(np.flatnonzero(_flags(pad + [2.5, 0.0, 2.6])[0][5])) == [5]
    assert list(np.flatnonzero(_flags(pad + [2.5, 2.6, 0.1])[0][5])) == [4]  # reported when the pattern completes
    assert list(np.flatnonzero(_flags(pad + [2.5, -2.5, 0.0])[0][5])) == []  # opposite sides do not combine
    assert list(np.flatnonzero(_flags(pad + [2.5, 0.0, 0.0, 2.6])[0][5])) == []  # outside the 3-point window
    assert list(np.flatnonzero(_flags(pad + [2.0, 2.5, 0.0])[0][5])) == []  # exactly 2 sigma is not beyond
    assert _flags(pad + [-2.5, 0.0, -2.6])[1][5]["neg"][5]
    assert not _flags(pad + [-2.5, 0.0, -2.6])[1][5]["pos"].any()


def test_rule6_is_four_of_five_beyond_one_sigma_on_the_same_side_ending_at_the_current_point():
    pad = [0.0] * 4  # a full 5-point window needs history
    assert list(np.flatnonzero(_flags(pad + [1.5, 1.5, 0.0, 1.5, 1.5])[0][6])) == [8]
    assert list(np.flatnonzero(_flags(pad + [1.5, 1.5, 0.0, 0.0, 1.5])[0][6])) == []  # only 3 of 5
    assert list(np.flatnonzero(_flags(pad + [1.5, -1.5, 1.5, 1.5, 1.5])[0][6])) == [8]  # 4 same-side of 5
    assert list(np.flatnonzero(_flags(pad + [1.5, -1.5, -1.5, 1.5, 1.5])[0][6])) == []  # sides do not combine
    assert list(np.flatnonzero(_flags(pad + [1.5, 1.5, 1.5, 1.5, 0.0])[0][6])) == [7]  # completes at the 4th
    assert list(np.flatnonzero(_flags(pad + [1.0, 1.0, 1.0, 1.0, 1.0])[0][6])) == []  # exactly 1 sigma is not beyond
    assert _flags(pad + [-1.5, -1.5, 0.0, -1.5, -1.5])[1][6]["neg"][8]


def test_rule7_needs_fifteen_points_within_one_sigma_of_the_centre():
    assert list(np.flatnonzero(_flags([0.4, -0.4] * 7 + [0.0])[0][7])) == [14]
    assert list(np.flatnonzero(_flags([0.4, -0.4] * 7)[0][7])) == []
    z = [0.4] * 7 + [1.0] + [0.4] * 7
    assert list(np.flatnonzero(_flags(z)[0][7])) == []  # exactly 1 sigma is not within
    z = [0.4] * 7 + [np.nan] + [0.4] * 7
    assert list(np.flatnonzero(_flags(z)[0][7])) == []  # missing baseline breaks the run


def test_nominal_rule_rates_agree_with_theory_for_iid_normal_data():
    rates = quant._spc_nominal_rates()
    p1 = 2 * (1 - 0.5 * math.erfc(-3 / math.sqrt(2))) * 100
    assert rates[1] == pytest.approx(p1, rel=0.15) and p1 == pytest.approx(0.27, abs=0.001)
    assert rates[2] == pytest.approx(2 * 0.5**9 * 100, rel=0.2)
    assert rates[3] == pytest.approx(2 / math.factorial(6) * 100, rel=0.15)
    assert rates[4] == pytest.approx(2 * 199360981 / math.factorial(14) * 100, rel=0.15)  # 2*E_14/14!
    p2 = 0.5 * math.erfc(2 / math.sqrt(2))
    assert rates[5] == pytest.approx(2 * p2 * (1 - (1 - p2) ** 2) * 100, rel=0.15)
    p1s = 0.5 * math.erfc(1 / math.sqrt(2))
    assert rates[6] == pytest.approx(2 * p1s * (4 * p1s**3 * (1 - p1s) + p1s**4) * 100, rel=0.15)
    assert rates[7] == pytest.approx(0.6826894921**15 * 100, rel=0.15)


def _spc(close, params=None):
    return ControlChartResult.model_validate(
        quant.compute_statistical_control_chart_strategy(ctx_of(frame_of(close), params)))


def test_control_limits_exclude_the_point_being_tested_so_outliers_are_not_masked():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 400)
    r[300] = 0.08  # an 8-sigma shock
    close = 100 * np.exp(np.cumsum(r))
    m = _spc(close, ControlChartParams(series_points=500, window=60))
    d = str(pd.bdate_range(datetime.date(2015, 1, 5), periods=400)[300].date())
    row = next(c for c in m.chart_data if c.date == d)
    assert row.z_score > 6 and 1 in row.rules
    assert any(e.rule == 1 and e.date == d and e.direction == "above" for e in m.events)
    # an inclusive-baseline z could never exceed (n-1)/sqrt(n) = 7.7 and would be diluted; ours is not
    assert row.upper_control_limit < row.value


def test_control_limits_equal_independent_trailing_window_statistics():
    close = random_walk(400, seed=13, vol=0.012)
    w = 50
    m = _spc(close, ControlChartParams(window=w, series_points=500))
    r = np.diff(np.log(close)) * 100.0  # log returns in %, r[i] is the return of bar i+1
    dates = list(pd.bdate_range(datetime.date(2015, 1, 5), periods=400))
    by = {c.date: c for c in m.chart_data}
    for i in (60, 150, 299):
        base = r[i - w:i]  # the w returns BEFORE the tested one (r[i])
        c = by[str(dates[i + 1].date())]
        assert c.value == pytest.approx(r[i], abs=1e-4)
        assert c.center == pytest.approx(base.mean(), abs=1e-4)
        assert c.upper_control_limit == pytest.approx(base.mean() + 3 * base.std(ddof=1), abs=1e-3)
        assert c.lower_1sigma == pytest.approx(base.mean() - base.std(ddof=1), abs=1e-3)
        assert c.z_score == pytest.approx((r[i] - base.mean()) / base.std(ddof=1), abs=2e-3)
    mr = _spc(close, ControlChartParams(window=w, series_points=500, sigma_method="moving_range"))
    c = {x.date: x for x in mr.chart_data}[str(dates[300].date())]
    base = r[299 - w:299]
    assert c.upper_control_limit - c.center == pytest.approx(3 * np.abs(np.diff(base)).mean() / 1.128, abs=1e-3)


def test_control_chart_uses_no_future_data():
    close = random_walk(600, seed=4)
    full = _spc(close, ControlChartParams(series_points=5000))
    cut = _spc(close[:450], ControlChartParams(series_points=5000))
    by = {c.date: c for c in full.chart_data}
    for c in cut.chart_data:
        o = by[c.date]
        assert (c.z_score, c.center, c.rules) == (o.z_score, o.center, o.rules)


def test_control_chart_state_follows_the_active_rules_and_the_last_bar():
    base = np.random.default_rng(2).normal(0, 0.01, 300)
    up, dn = base.copy(), base.copy()
    up[-1], dn[-1] = 0.09, -0.09
    s_up = _spc(100 * np.exp(np.cumsum(up)))
    s_dn = _spc(100 * np.exp(np.cumsum(dn)))
    assert s_up.current.state == "out_of_control_above" and 1 in s_up.current.active_rules
    assert s_dn.current.state == "out_of_control_below" and s_dn.current.zone == "beyond_3_sigma_below"
    assert s_up.current.upper_control_limit == pytest.approx(s_up.current.center + 3 * s_up.current.sigma, abs=2e-3)
    zigzag = _spc(100 * np.exp(np.cumsum(np.tile([0.004, -0.004], 150))))
    assert 4 in zigzag.current.active_rules  # 14 alternating points: a direction-free rule
    assert zigzag.current.state == "out_of_control_other"
    assert next(e for e in zigzag.events if e.rule == 4).direction == "none"


def test_moving_range_sigma_agrees_with_std_for_iid_data_and_differs_under_a_level_shift():
    iid = np.random.default_rng(3).normal(0, 0.01, 800)
    a = _spc(100 * np.exp(np.cumsum(iid)), ControlChartParams(sigma_method="std"))
    b = _spc(100 * np.exp(np.cumsum(iid)), ControlChartParams(sigma_method="moving_range"))
    assert b.current.sigma == pytest.approx(a.current.sigma, rel=0.35)
    shifted = np.r_[iid[:755], iid[755:] + 0.02]  # a mean jump inside the final 90-bar window
    s1 = _spc(100 * np.exp(np.cumsum(shifted)), ControlChartParams(sigma_method="std", window=90))
    s2 = _spc(100 * np.exp(np.cumsum(shifted)), ControlChartParams(sigma_method="moving_range", window=90))
    assert s2.current.sigma < s1.current.sigma  # MR sigma ignores the level shift


def test_control_chart_reports_assumption_violations_honestly():
    heavy = 100 * np.exp(np.cumsum(np.random.default_rng(5).standard_t(3, 1500) * 0.006))
    m = _spc(heavy)
    chk = m.assumption_checks
    assert chk.beyond_3sigma_rate_pct > 3 * chk.nominal_beyond_3sigma_rate_pct
    assert chk.excess_kurtosis > 1 and any("fat-tailed" in w for w in m.warnings)
    r1 = next(r for r in m.rules if r.id == 1)
    assert r1.trigger_rate_pct > r1.nominal_rate_pct > 0
    p = _spc(random_walk(500, seed=1), ControlChartParams(series="price"))
    assert "non-stationary" in p.assumption_checks.stationarity_note and any("non-stationary" in w for w in p.warnings)
    assert p.parameters.series == "price" and p.parameters.value_unit == "price"


def test_control_chart_rule_selection_and_validation():
    close = random_walk(600, seed=7)
    m = _spc(close, ControlChartParams(rules="5, 1"))
    assert m.parameters.rules_enabled == [1, 5]
    assert [r.enabled for r in m.rules] == [True, False, False, False, True, False, False]
    assert all(r.trigger_bars == 0 for r in m.rules if not r.enabled)
    assert {e.rule for e in m.events} <= {1, 5}
    for bad in ("0", "8", "a,b", ""):
        with pytest.raises(ValueError):
            ControlChartParams(rules=bad)
    with pytest.raises(ValueError):
        ControlChartParams(window=5)


def test_control_chart_unavailable_when_history_is_too_short():
    with pytest.raises(Set3StrategyUnavailable, match="at least"):
        quant.compute_statistical_control_chart_strategy(ctx_of(frame_of(random_walk(70))))


def test_control_chart_emits_no_buy_sell_signal_and_documents_the_rules():
    res = quant.compute_statistical_control_chart_strategy(ctx_of(frame_of(random_walk(700, seed=8))))
    m = ControlChartResult.model_validate(res)
    assert [r.id for r in m.rules] == [1, 2, 3, 4, 5, 6, 7] and all(r.definition for r in m.rules)
    assert not any(w in json.dumps(res).lower() for w in ('"buy"', '"sell"', '"hold"'))
    assert any("buy / sell" in s.lower() for s in m.limitations)
    assert m.current.state in ("in_control", "out_of_control_above", "out_of_control_below", "out_of_control_other")
    assert json.dumps(res, allow_nan=False)


# ---------------------------------------------------------------------------
# API: existing Set 3 endpoints expose the new strategies (no new routes)
# ---------------------------------------------------------------------------


def _inject(env, world=None):
    close, open_, vol, _ = world or setup_world(effect=1.0, seed=3)
    env.rows["VOO"] = ohlcv_rows(close, open_=open_, volume=vol, start=datetime.date(2016, 1, 4))


def test_technical_set3_exposes_the_rsi_macd_strategy_with_configurable_parameters(env):
    r = env.get(TECH)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["category"] == "technical" and d["setName"] == "set3"
    assert [s["key"] for s in d["registeredStrategies"]] == [RSI_MACD_ID, "moving_average_cross", "market_profile"]
    s = d["strategies"]["rsiMacdStrategy"]
    for field in ("strategyId", "name", "category", "description", "parameters", "rules", "current",
                  "summary", "signals", "historicalOutcomes", "chartData", "interpretation",
                  "assumptions", "limitations", "warnings"):
        assert field in s, field
    assert s["parameters"]["rsiPeriod"] == 14 and s["parameters"]["macdSlow"] == 26
    custom = env.get(TECH + "?rsi_period=10&rsi_oversold=35&rsi_overbought=65&macd_fast=8&macd_slow=21&macd_signal=5&series_points=40")
    c = custom.json()["data"]["strategies"]["rsiMacdStrategy"]
    assert c["parameters"]["rsiPeriod"] == 10 and c["parameters"]["macdSignal"] == 5
    assert len(c["chartData"]) == 40 and c["rules"]["buy"].startswith("RSI(10) < 35")


def test_technical_set3_rejects_invalid_parameters_and_unknown_strategies(env):
    r = env.get(TECH + "?macd_fast=30&macd_slow=26")
    assert r.status_code == 422 and "macd_fast must be smaller" in json.dumps(r.json())
    assert env.get(TECH + "?rsi_oversold=60").status_code == 422
    r = env.get(TECH + "?strategies=nope")
    assert r.status_code == 422 and RSI_MACD_ID in json.dumps(r.json())
    assert env.get(TECH + "?strategies=rsi_macd_strategy").status_code == 200


def test_technical_set3_reports_unavailable_when_history_is_too_short(env):
    env.rows["VOO"] = make_rows(40)
    r = env.get(TECH)
    d = r.json()["data"]
    assert r.status_code == 200 and d["strategies"]["rsiMacdStrategy"] is None
    assert "at least" in d["unavailable"][RSI_MACD_ID]


def test_quantitative_set3_exposes_bayesian_and_control_chart_models(env):
    _inject(env)
    r = env.get(Q + "?" + FAST + "bayes_horizon_days=2&bayes_seed=5&spc_window=40&spc_rules=1,2,5")
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert [s["key"] for s in d["registeredStrategies"]] == [RAND_ID, AVP_ID, FED_ID, BAYES_ID, SPC_ID, "short_iron_condor", "compound_growth_calculator", "money_flow_divergence"]
    st = d["strategies"]
    assert st["randomizedInvestmentSimulation"] is not None  # existing strategy preserved
    b = st["bayesianReturnRiskModel"]
    assert b["category"] == "quantitative" and b["parameters"]["horizonDays"] == 2 and b["parameters"]["seed"] == 5
    for field in ("baseline", "conditional", "comparison", "kelly", "predictivePdfChart",
                  "meanPosteriorPdfChart", "empiricalHistogram", "recentEvents", "assumptions", "limitations"):
        assert field in b, field
    assert b["baseline"]["predictive"]["var95Pct"] is not None
    c = st["statisticalControlChartStrategy"]
    assert c["parameters"]["window"] == 40 and c["parameters"]["rulesEnabled"] == [1, 2, 5]
    assert len(c["rules"]) == 7 and len(c["chartData"]) == 250 and c["current"]["state"]
    assert d["unavailable"].get(BAYES_ID) is None and d["unavailable"].get(SPC_ID) is None


def test_quantitative_set3_strategy_filter_runs_only_the_selected_models(env):
    _inject(env)
    r = env.get(Q + "?strategies=" + BAYES_ID)
    st = r.json()["data"]["strategies"]
    assert st["bayesianReturnRiskModel"] is not None
    assert st["statisticalControlChartStrategy"] is None and st["randomizedInvestmentSimulation"] is None
    assert st["asymmetricVolatilityPersistence"] is None
    r = env.get(Q + "?strategies=" + SPC_ID + "," + BAYES_ID)
    st = r.json()["data"]["strategies"]
    assert st["bayesianReturnRiskModel"] and st["statisticalControlChartStrategy"]


def test_quantitative_set3_validates_new_parameters(env):
    _inject(env)
    assert env.get(Q + "?spc_rules=9&strategies=" + SPC_ID).status_code == 422
    assert env.get(Q + "?bayes_prior_dof=2&strategies=" + BAYES_ID).status_code == 422
    assert env.get(Q + "?bayes_setup_direction=sideways").status_code == 422
    assert env.get(Q + "?bayes_kelly_cap=1.5").status_code == 422
    assert env.get(Q + "?spc_window=10").status_code == 422


def test_quantitative_set3_new_models_are_cached_per_parameter_set(env):
    _inject(env)
    url = Q + "?strategies=" + BAYES_ID + "," + SPC_ID
    first = env.get(url).json()
    sets_after_first = len(env.cache.sets)
    assert sets_after_first >= 1 and all(k.startswith("tw:set3:quantitative:VOO:") for k in env.cache.sets)
    second = env.get(url).json()
    assert first == second and len(env.cache.sets) == sets_after_first  # served from cache
    env.get(url + "&bayes_horizon_days=3")
    assert len(env.cache.sets) == sets_after_first + 1  # different parameters -> different key


def test_quantitative_set3_reports_unavailable_per_strategy_without_breaking_others(env):
    env.rows["VOO"] = make_rows(45)  # < 51 bars (Bayesian) and < 90 bars (control chart); simulation needs 20
    r = env.get(Q + "?" + FAST)
    d = r.json()["data"]
    assert r.status_code == 200
    assert d["strategies"]["bayesianReturnRiskModel"] is None and BAYES_ID in d["unavailable"]
    assert d["strategies"]["statisticalControlChartStrategy"] is None and SPC_ID in d["unavailable"]
    assert d["strategies"]["randomizedInvestmentSimulation"] is not None  # sibling unaffected


def test_new_models_failure_is_isolated_and_does_not_leak_internals(env, monkeypatch):
    _inject(env)

    def boom(ctx):
        raise RuntimeError("secret internal detail")

    reg = CATEGORY_REGISTRIES["quantitative"]
    monkeypatch.setitem(reg, BAYES_ID, type(reg[BAYES_ID])(
        key=BAYES_ID, title="x", category="quantitative", compute=boom))
    r = env.get(Q + "?strategies=" + BAYES_ID + "," + SPC_ID)
    d = r.json()["data"]
    assert r.status_code == 200 and d["strategies"]["bayesianReturnRiskModel"] is None
    assert d["strategies"]["statisticalControlChartStrategy"] is not None
    assert "secret" not in r.text and BAYES_ID in d["unavailable"]
    assert env.cache.sets == []  # a transient failure is never cached
