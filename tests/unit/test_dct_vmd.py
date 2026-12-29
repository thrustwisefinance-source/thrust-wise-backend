"""
DCT-MFRFNN / VMD-MFRFNN: POST /api/stocks/predictive/dct-vmd

Numerical building blocks (causal DCT low-pass, VMD), per-stock forecasting, universe batching /
failure isolation / caching, and the endpoint. No network, database or Redis access.
"""

import os

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://u:p@localhost:5432/test")
os.environ.setdefault("EODHD_API_TOKEN", "test")

import asyncio  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.database import get_db  # noqa: E402
from app.exceptions import register_exception_handlers  # noqa: E402
from app.routers import stocks_predictive  # noqa: E402
from app.services import dct_vmd_forecasting as dv  # noqa: E402

N = 400
IDX = pd.bdate_range(end=pd.Timestamp("2026-12-24"), periods=N)
FAST = dv.Config(evaluation_origins=5, pso_iterations=3, pso_particles=4, vmd_max_iter=25)


def walk(seed=1, n=N):
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n))), index=IDX[-n:])


def cyclic(seed=3, n=N):
    rng = np.random.default_rng(seed)
    r = 0.01 * np.sin(np.arange(n) / 6) + rng.normal(0, 0.004, n)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=IDX[-n:])


@pytest.fixture(autouse=True)
def _clear_memo():
    dv._memo.clear()


# ----------------------------------------------------------------- building blocks
def test_dct_lowpass_keeps_trend_and_removes_high_frequency_and_is_causal():
    t = np.arange(200)
    x = 0.05 * t + np.sin(t * 2.6)  # trend + near-Nyquist oscillation
    s = dv.dct_smooth_causal(x, 32, 85)
    assert np.isnan(s[:31]).all() and not np.isnan(s[31:]).any()
    assert np.std(np.diff(s[40:])) < 0.3 * np.std(np.diff(x[40:]))
    assert dv.dct_lowpass_filter(32, 85).sum() == pytest.approx(1.0)  # constants pass unchanged
    x2 = x.copy()
    x2[150:] += 50  # changing the future must not move earlier smoothed values
    assert np.allclose(dv.dct_smooth_causal(x2, 32, 85)[:150], s[:150], equal_nan=True)


def test_dct_kept_coefficients_follow_the_paper_formula():
    f = dv.dct_lowpass_filter(32, 85)
    c = dv.dct_matrix(32)
    n_keep = int(np.floor(32 * 0.15)) + 1
    assert n_keep == 5
    mask = np.zeros(32)
    mask[:n_keep] = 1
    assert np.allclose(f, (c.T * mask) @ c[:, -1])
    assert np.allclose(c @ c.T, np.eye(32), atol=1e-9)  # orthonormal


def test_vmd_separates_two_tones_and_orders_modes_by_frequency():
    t = np.arange(512)
    slow, fast = np.sin(2 * np.pi * t / 128), 0.6 * np.sin(2 * np.pi * t / 12)
    modes = dv.vmd(slow + fast, 2, max_iter=100)
    assert modes.shape == (2, 512)
    assert np.corrcoef(modes[0], slow)[0, 1] > 0.95 and np.corrcoef(modes[1], fast)[0, 1] > 0.9
    assert np.abs(modes.sum(0) - (slow + fast)).max() < 0.3


def test_targets_never_use_values_before_the_origin_and_mark_unavailable_future():
    series = np.arange(10, dtype=float)
    Y = dv._targets(series, series, 3)
    assert Y[2, 0] == 1 and Y[2, 2] == 3
    assert np.isnan(Y[8, 1]) and np.isnan(Y[9, 0])


# ----------------------------------------------------------------- one stock
def test_forecast_stock_returns_both_methods_with_metrics_and_dates():
    r = dv.forecast_stock("AAA", walk(), FAST)
    for key in ("dct_mfrfnn", "vmd_mfrfnn"):
        m = r[key]
        assert m["status"] == "ok" and len(m["predictions"]) == 5
        assert [p["step"] for p in m["predictions"]] == [1, 2, 3, 4, 5]
        d = [pd.Timestamp(p["date"]) for p in m["predictions"]]
        assert d == sorted(d) and d[0] > IDX[-1] and all(x.weekday() < 5 for x in d)
        met = m["metrics"]
        for f in ("mae", "rmse", "mape", "directional_accuracy", "baseline_rmse", "rmse_improvement_pct"):
            assert met[f] is not None, f
        assert 0 <= met["directional_accuracy"] <= 100 and met["mae"] <= met["rmse"] + 1e-9
        assert len(met["horizon_metrics"]) == 5
        assert met["train_observations"] + met["test_observations"] == N
        assert all(p["predicted_price"] > 0 for p in m["predictions"])


def test_models_find_structure_when_there_is_some():
    r = dv.forecast_stock("CYC", cyclic(), dv.Config(evaluation_origins=8))
    assert r["dct_mfrfnn"]["metrics"]["rmse_improvement_pct"] > 10
    assert r["vmd_mfrfnn"]["metrics"]["rmse_improvement_pct"] > 10


def test_horizon_is_configurable():
    r = dv.forecast_stock("AAA", walk(), dv.Config(horizon=3, evaluation_origins=4, pso_iterations=3, pso_particles=4))
    assert len(r["dct_mfrfnn"]["predictions"]) == 3 and len(r["vmd_mfrfnn"]["metrics"]["horizon_metrics"]) == 3


def test_deterministic_for_the_same_symbol():
    a = dv.forecast_stock("AAA", walk(), FAST)["dct_mfrfnn"]["predictions"]
    b = dv.forecast_stock("AAA", walk(), FAST)["dct_mfrfnn"]["predictions"]
    assert a == b


def test_insufficient_history_and_flat_series_are_rejected_with_a_reason():
    with pytest.raises(dv.ForecastError, match="at least"):
        dv.forecast_stock("S", walk(n=120), FAST)
    with pytest.raises(dv.ForecastError, match="flat"):
        dv.forecast_stock("F", pd.Series(50.0, index=IDX), FAST)


def test_one_failing_method_does_not_hide_the_other(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("vmd exploded")

    monkeypatch.setattr(dv, "vmd", boom)
    r = dv.forecast_stock("AAA", walk(), FAST)
    assert r["dct_mfrfnn"]["status"] == "ok"
    assert r["vmd_mfrfnn"]["status"] == "failed" and r["vmd_mfrfnn"]["predictions"] == []


# ----------------------------------------------------------------- universe
def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def test_universe_isolates_failures_and_counts():
    series = {"OK1": walk(1), "OK2": cyclic(2), "SHORT": walk(3, n=100)}
    meta = {"OK1": {"name": "One Inc", "sector": "Tech"}}
    out = _run(dv.forecast_universe(series, meta, FAST, time_budget_seconds=120))
    assert sorted(r["symbol"] for r in out["results"]) == ["OK1", "OK2"]
    assert [f["symbol"] for f in out["failures"]] == ["SHORT"] and "at least" in out["failures"][0]["reason"]
    assert out["pending"] == []
    assert next(r for r in out["results"] if r["symbol"] == "OK1")["company_name"] == "One Inc"


def test_time_budget_leaves_pending_and_results_are_cached_for_the_next_call():
    series = {f"S{i}": walk(i) for i in range(1, 4)}
    first = _run(dv.forecast_universe(series, {}, FAST, time_budget_seconds=0))
    assert first["results"] == [] and len(first["pending"]) == 3
    full = _run(dv.forecast_universe(series, {}, FAST, time_budget_seconds=120))
    assert len(full["results"]) == 3 and full["cache_hits"] == 0
    again = _run(dv.forecast_universe(series, {}, FAST, time_budget_seconds=120))
    assert again["cache_hits"] == 3 and len(again["results"]) == 3


def test_cache_is_keyed_by_parameters():
    series = {"S1": walk(1)}
    _run(dv.forecast_universe(series, {}, FAST, time_budget_seconds=120))
    other = dv.Config(evaluation_origins=5, pso_iterations=3, pso_particles=4, vmd_max_iter=25, horizon=3)
    out = _run(dv.forecast_universe(series, {}, other, time_budget_seconds=120))
    assert out["cache_hits"] == 0


# ----------------------------------------------------------------- endpoint
@pytest.fixture
def client(monkeypatch):
    members = [SimpleNamespace(symbol=s, name=f"{s} Inc", sector="Tech", industry="X")
               for s in ("AAA", "BBB", "CCC", "DDD")]
    state = {"series": {"AAA": walk(1), "BBB": cyclic(2), "CCC": walk(3, n=90)}}  # DDD: no prices

    async def get_universe(db, key):
        return members

    async def load(db, symbols, bars):
        return {s: v for s, v in state["series"].items() if s in symbols}

    monkeypatch.setattr(stocks_predictive.scanner_universe, "get_stock_universe", get_universe)
    monkeypatch.setattr(stocks_predictive, "_load_universe_closes", load)
    # cheaper network settings so the endpoint tests stay fast (request fields still flow through)
    monkeypatch.setattr(dv, "Config", lambda **kw: _FastConfig(**kw))
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(stocks_predictive.router, prefix="/api")

    async def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    c = TestClient(app, raise_server_exceptions=False)
    c.state = state
    return c


def _FastConfig(**kw):
    base = dict(evaluation_origins=5, pso_iterations=3, pso_particles=4, vmd_max_iter=25)
    base.update(kw)
    return _RealConfig(**base)


_RealConfig = dv.Config

URL = "/api/stocks/predictive/dct-vmd"


def test_endpoint_processes_the_whole_universe_with_partial_failures(client):
    r = client.post(URL, json={})
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["universeSize"] == 4 and d["processed"] == 2 and d["failed"] == 2 and d["pending"] == 0
    assert d["complete"] is True and d["model"] == "DCT-MFRFNN, VMD-MFRFNN" and d["horizon"] == 5
    assert [x["symbol"] for x in d["results"]] == ["AAA", "BBB"]
    reasons = {f["symbol"]: f["reason"] for f in d["failures"]}
    assert set(reasons) == {"CCC", "DDD"} and "No stored price history" in reasons["DDD"]
    row = d["results"][0]
    for f in ("symbol", "companyName", "lastClose", "lastDate", "dctMfrfnn", "vmdMfrfnn"):
        assert f in row, f
    for key in ("dctMfrfnn", "vmdMfrfnn"):
        assert len(row[key]["predictions"]) == 5
        m = row[key]["metrics"]
        for f in ("mae", "rmse", "mape", "directionalAccuracy", "baselineRmse"):
            assert f in m, f
    assert "could not be modelled" in r.json()["message"]


def test_endpoint_accepts_no_body_and_configurable_horizon(client):
    assert client.post(URL).status_code == 200
    r = client.post(URL, json={"horizon": 3, "maxStocks": 2})
    d = r.json()["data"]
    assert d["horizon"] == 3 and d["universeSize"] == 2 and len(d["results"][0]["dctMfrfnn"]["predictions"]) == 3


def test_endpoint_validation_and_unknown_universe(client):
    assert client.post(URL, json={"horizon": 99}).status_code == 422
    assert client.post(URL, json={"universe": "nope"}).status_code == 404


def test_existing_linear_regression_routes_are_still_registered():
    paths = {(r.path, tuple(sorted(r.methods))) for r in stocks_predictive.router.routes}
    assert ("/stocks/{symbol}/predictive/linear-regression", ("GET",)) in paths
    assert ("/stocks/predictive/linear-regression", ("GET",)) in paths
    assert ("/stocks/predictive/dct-vmd", ("POST",)) in paths
