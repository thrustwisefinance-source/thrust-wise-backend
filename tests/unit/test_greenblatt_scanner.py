"""
Greenblatt Magic Formula as a Quantitative Set 3 STOCK SCANNER:

    GET /api/scanners/quantitative_set3?scanner=greenblatt_magic_formula

Whole-universe, no symbol parameter, ranked once, paginated afterwards. The ETF strategy
routes must no longer carry Greenblatt. No network / database / Redis access.
"""

import os

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://u:p@localhost:5432/test")
os.environ.setdefault("EODHD_API_TOKEN", "test")

import json  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.database import get_db  # noqa: E402
from app.exceptions import register_exception_handlers  # noqa: E402
from app.routers import scanners_set3  # noqa: E402
from app.schemas import QuantitativeStrategies, StrategyAnalytics  # noqa: E402
from app.scanners.set_3_scanners.services import cache_service  # noqa: E402
from app.strategies.set_3_strategies import CATEGORY_REGISTRIES  # noqa: E402
from tests.unit.test_valuation_strategies import _cand, _snapshot  # noqa: E402

URL = "/api/scanners/quantitative_set3?scanner=greenblatt_magic_formula"


def member(sym, sector="Technology"):
    return SimpleNamespace(symbol=sym, name=f"{sym} Inc", sector=sector, industry="X", universe="sp500")


def make_universe(n_good=30):
    """n_good rankable stocks with distinct EBIT yields, plus: a bank (excluded sector), a stock
    with no fundamentals row, one whose snapshot is corrupt and one with missing EBIT."""
    members, snaps = [], {}
    for i in range(n_good):
        sym = f"S{i:03d}"
        cand = _cand(sym, 50 + 7 * i, 1000 + 13 * i, 500, 100, 300, 50, 300 + 5 * i)
        members.append(member(sym))
        snaps[sym] = _snapshot(sym, cand)
    members.append(member("BANK", "Financials"))
    snaps["BANK"] = _snapshot("BANK", _cand("BANK", 100, 1000, 500, 100, 300, 50, 300), sector="Financials")
    members.append(member("NODATA"))  # no snapshot at all
    members.append(member("CORRUPT"))
    snaps["CORRUPT"] = SimpleNamespace(
        symbol="CORRUPT", company_name="CORRUPT Inc", sector="Technology", industry="X",
        valuation_inputs_json="{not json", annual_eps_history_json="[]",
    )
    members.append(member("NOEBIT"))
    snaps["NOEBIT"] = _snapshot("NOEBIT", dict(_cand("NOEBIT", 100, 1000, 500, 100, 300, 50, 300), ebit=None))
    return members, snaps


@pytest.fixture
def env(monkeypatch):
    members, snaps = make_universe()
    calls = {"universe": 0}
    store: dict = {}

    async def get_universe(db, key):
        calls["universe"] += 1
        return members

    async def load_snaps(db, symbols):
        return {s: snaps[s] for s in symbols if s in snaps}

    async def get_cached(key):
        return store.get(key)

    async def set_cached(key, value, ttl):
        store[key] = json.loads(json.dumps(value))

    monkeypatch.setattr(scanners_set3.scanner_universe, "get_stock_universe", get_universe)
    monkeypatch.setattr(scanners_set3.scanner_data, "load_fundamentals_snapshots", load_snaps)
    monkeypatch.setattr(cache_service, "get_cached", get_cached)
    monkeypatch.setattr(cache_service, "set_cached", set_cached)

    app = FastAPI()
    register_exception_handlers(app)

    async def no_db():
        yield None

    app.dependency_overrides[get_db] = no_db
    app.include_router(scanners_set3.router, prefix="/api")
    client = TestClient(app, raise_server_exceptions=False)
    client.calls, client.members, client.snaps, client.store = calls, members, snaps, store
    return client


def body(r):
    assert r.status_code == 200, r.text
    return r.json()["data"]


def test_scans_the_whole_universe_without_any_symbol(env):
    d = body(env.get(URL + "&limit=500"))
    assert d["scannerId"] == "greenblatt_magic_formula" and d["category"] == "quantitative"
    assert d["scanStatus"] == "complete" and d["universe"] == "sp500"
    s = d["summary"]
    assert s["totalUniverse"] == len(env.members) == 34
    assert s["evaluated"] == 30 and s["excluded"] == 4 and s["rankedTotal"] == 30
    assert s["evaluated"] + s["excluded"] == s["totalUniverse"]
    assert len(d["results"]) == 30  # not capped to a top-N
    assert d["pagination"] == {"total": 30, "limit": 500, "offset": 0, "returned": 30, "hasMore": False}


def test_results_are_ranked_best_first_with_all_metrics(env):
    rows = body(env.get(URL + "&limit=500"))["results"]
    positions = [r["overallPosition"] for r in rows]
    assert positions == list(range(1, 31))
    combined = [r["combinedRank"] for r in rows]
    assert combined == sorted(combined)
    r0 = rows[0]
    for key in ("symbol", "companyName", "earningsYieldPercent", "returnOnCapitalPercent",
                "earningsYieldRank", "returnOnCapitalRank", "combinedRank", "ebit",
                "enterpriseValue", "investedCapital", "sector", "ranked"):
        assert key in r0
    assert r0["ranked"] is True
    assert r0["combinedRank"] == r0["earningsYieldRank"] + r0["returnOnCapitalRank"]


def test_ranking_matches_the_existing_engine_exactly(env):
    """The scanner must reuse the existing implementation, not re-implement it."""
    from app.scanners import data as scanner_data
    from app.services import strategies as st

    cands = []
    for m in env.members:
        snap = env.snaps.get(m.symbol)
        try:
            inputs = scanner_data.valuation_inputs_from_snapshot(snap)
        except Exception:  # noqa: BLE001
            inputs = None
        cands.append(scanner_data.build_magic_formula_candidate(
            m.symbol, getattr(snap, "company_name", None) or m.name, m.sector, m.industry, inputs))
    expected = [r["symbol"] for r in st.screen_magic_formula(cands, "sp500")["ranked"]]
    got = [r["symbol"] for r in body(env.get(URL + "&limit=500"))["results"]]
    assert got == expected


def test_pagination_slices_one_consistent_ranking_and_scans_once(env):
    full = body(env.get(URL + "&limit=500"))["results"]
    env.calls["universe"] = 0
    p1 = body(env.get(URL + "&limit=10&offset=0"))
    p2 = body(env.get(URL + "&limit=10&offset=10"))
    p4 = body(env.get(URL + "&limit=10&offset=30"))
    assert [r["symbol"] for r in p1["results"] + p2["results"]] == [r["symbol"] for r in full[:20]]
    assert p1["pagination"]["hasMore"] is True and p1["pagination"]["total"] == 30
    assert p2["results"][0]["overallPosition"] == 11  # global rank, not restarted per page
    assert p4["results"] == [] and p4["pagination"]["hasMore"] is False
    assert env.calls["universe"] == 0  # every page was served from the completed scan


def test_one_failing_stock_never_stops_the_scan_and_exclusions_are_reported(env):
    d = body(env.get(URL + "&limit=500"))
    reasons = {e["symbol"]: e["reason"] for e in d["excluded"]}
    assert reasons["BANK"] == "excluded_sector"
    assert reasons["NODATA"] == "no_fundamentals_data"
    assert reasons["NOEBIT"] == "insufficient_or_invalid_financial_data"
    assert "CORRUPT" in reasons  # the corrupt snapshot is excluded, not fatal
    assert d["summary"]["excludedByReason"]["excluded_sector"] == 1
    assert not {"BANK", "NODATA", "NOEBIT", "CORRUPT"} & {r["symbol"] for r in d["results"]}
    assert all(r["earningsYieldRank"] is not None for r in d["results"])  # no fabricated values


def test_calculation_error_in_one_stock_is_isolated(env, monkeypatch):
    from app.services import strategies as st

    real = st.compute_magic_formula_metrics

    def flaky(cand, today=None):
        if cand.get("symbol") == "S005":
            raise RuntimeError("boom")
        return real(cand, today)

    monkeypatch.setattr(st, "compute_magic_formula_metrics", flaky)
    d = body(env.get(URL + "&limit=500&use_cache=false"))
    assert d["summary"]["evaluated"] == 29
    assert {e["symbol"]: e["reason"] for e in d["excluded"]}["S005"] == "calculation_error"


def test_sector_filter_keeps_universe_ranks_and_sorting_options(env):
    d = body(env.get(URL + "&sector=technology&limit=500"))
    assert d["pagination"]["total"] == 30
    assert body(env.get(URL + "&sector=energy"))["results"] == []
    by_symbol = body(env.get(URL + "&sort=symbol&limit=500"))["results"]
    assert [r["symbol"] for r in by_symbol] == sorted(r["symbol"] for r in by_symbol)
    assert env.get(URL + "&sort=bogus").status_code == 422


def test_unavailable_when_nothing_has_inputs(env):
    env.snaps.clear()
    d = body(env.get(URL))
    assert d["scanStatus"] == "unavailable" and d["results"] == []
    assert "refresh" in d["unavailableReasons"][0]
    assert d["summary"]["evaluated"] == 0 and d["summary"]["excluded"] == d["summary"]["totalUniverse"]


def test_unknown_universe_and_not_ingested(env, monkeypatch):
    assert env.get(URL + "&universe=nope").status_code == 404
    env.members.clear()
    assert env.get(URL + "&use_cache=false").status_code == 503


def test_existing_quantitative_set3_scanners_still_work_and_default_is_unchanged(env):
    # default scanner is still the composite scorer (its route reads other dependencies, so we only
    # check routing/validation here: an invalid sort for the composite scanner is still rejected)
    r = env.get("/api/scanners/quantitative_set3?sort=score")
    assert r.status_code == 422 and "rank, symbol" in r.json()["message"]
    assert env.get("/api/scanners/quantitative_set3?scanner=dividend_stock_screener&sort=bogus").status_code == 422


# ---------------------------------------------------------------------------
# Greenblatt is NOT an ETF strategy any more
# ---------------------------------------------------------------------------


def test_greenblatt_is_not_registered_in_any_etf_strategy_registry_or_schema():
    for registry in CATEGORY_REGISTRIES.values():
        assert not any("greenblatt" in k or "magic" in k for k in registry)
    assert "greenblatt_magic_formula" not in QuantitativeStrategies.model_fields
    assert "greenblatt_magic_formula" not in StrategyAnalytics.model_fields
    from app.schemas.strategies_set3 import QUANTITATIVE_SET3_STRATEGY_KEYS

    assert not any("greenblatt" in k or "magic" in k for k in QUANTITATIVE_SET3_STRATEGY_KEYS)


def test_greenblatt_only_exposed_through_the_scanner_route():
    import app.main as main

    paths = main.app.openapi()["paths"]
    assert not any("greenblatt" in p.lower() or "magic" in p.lower() for p in paths)
    assert "/api/scanners/quantitative_set3" in paths
    text = json.dumps(paths["/api/scanners/quantitative_set3"])
    assert "greenblatt_magic_formula" in text
    for p in paths:
        if p.startswith("/api/etfs/") and "strategies" in p:
            assert "greenblatt" not in json.dumps(paths[p]).lower()
