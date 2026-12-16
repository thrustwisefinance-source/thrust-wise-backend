"""
Tests for GET /api/stocks/{symbol}/predictive/linear-regression.

yfinance is never contacted: the provider functions are replaced by fakes.
"""

import os

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://u:p@localhost:5432/test")
os.environ.setdefault("EODHD_API_TOKEN", "test")

import datetime  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.exceptions import register_exception_handlers  # noqa: E402
from app.routers import stocks_predictive  # noqa: E402
from app.scanners import yfinance_client  # noqa: E402
from app.services import linear_regression_prediction as lr  # noqa: E402


def make_ohlcv(n=600, seed=1, end=None):
    rng = np.random.default_rng(seed)
    end = end or pd.Timestamp.now().normalize()
    idx = pd.bdate_range(end=end, periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    return pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.002, n)),
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(1_000_000, 2_000_000, n).astype(float),
        },
        index=idx,
    )


@pytest.fixture
def client(monkeypatch):
    state = {"df": make_ohlcv(), "info": {"longName": "Test Corp", "currency": "USD"}}

    async def fake_hist(symbol, start, end):
        return state["df"] if symbol == "TEST" else None

    async def fake_info(symbol):
        return state["info"] if symbol == "TEST" else None

    monkeypatch.setattr(yfinance_client, "fetch_price_history_range", fake_hist)
    monkeypatch.setattr(yfinance_client, "fetch_info", fake_info)
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(stocks_predictive.router, prefix="/api")
    c = TestClient(app)
    c.state = state
    return c


URL = "/api/stocks/TEST/predictive/linear-regression"


def test_valid_symbol_returns_full_structure(client):
    r = client.get(URL + "?period=2y&forecast_days=5")
    assert r.status_code == 200
    d = r.json()["data"]
    assert d["symbol"] == "TEST" and d["companyName"] == "Test Corp"
    assert d["forecastHorizonDays"] == 5 and len(d["forecast"]) == 5
    for key in ("model", "split", "metrics", "trainMetrics", "baselineComparison", "historicalData",
                "testPredictions", "dataSource", "lastUpdated", "warnings", "disclaimer"):
        assert key in d
    assert {"r2", "mae", "rmse"} <= set(d["metrics"])
    assert d["baselineComparison"]["baseline"]["name"] == "Naive persistence"
    assert d["model"]["library"].startswith("scikit-learn")
    p = d["testPredictions"][0]
    assert {"date", "actual", "predicted", "baseline", "error"} <= set(p)


@pytest.mark.parametrize("h", [1, 10, 30])
def test_forecast_horizons(client, h):
    d = client.get(URL + f"?forecast_days={h}").json()["data"]
    assert len(d["forecast"]) == h
    dates = [f["date"] for f in d["forecast"]]
    assert dates == sorted(dates) and dates[0] > d["lastCloseDate"]
    assert all(pd.Timestamp(x).weekday() < 5 for x in dates)


def test_forecast_days_validation(client):
    assert client.get(URL + "?forecast_days=0").status_code == 422
    assert client.get(URL + "?forecast_days=31").status_code == 422
    assert client.get(URL + "?period=3y").status_code == 422


def test_split_is_chronological_without_overlap(client):
    d = client.get(URL).json()["data"]
    s = d["split"]
    assert s["train"]["endDate"] < s["test"]["startDate"]
    assert s["train"]["startDate"] < s["train"]["endDate"]
    n = s["train"]["observations"] + s["test"]["observations"]
    assert abs(s["test"]["observations"] / n - 0.2) < 0.02
    dates = [p["date"] for p in d["testPredictions"]]
    assert dates == sorted(dates)


def test_features_use_no_future_information():
    df = lr.normalize_ohlcv(make_ohlcv(120))
    full = lr.build_features(df)
    cut = lr.build_features(df.iloc[:80])
    # features for the first 80 rows are identical when later rows are removed -> no look-ahead
    pd.testing.assert_frame_equal(full.iloc[:80], cut)
    changed = df.copy()
    changed.iloc[-1, changed.columns.get_loc("close")] *= 2
    pd.testing.assert_frame_equal(full.iloc[:-1], lr.build_features(changed).iloc[:-1])


def test_metrics_match_manual_computation():
    a, p = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.5, 1.5, 3.5, 3.0])
    m = lr.regression_metrics(a, p)
    err = p - a
    assert m.mae == round(float(np.mean(np.abs(err))), 4)
    assert m.rmse == round(float(np.sqrt(np.mean(err**2))), 4)
    assert m.r2 == round(1 - float(np.sum(err**2) / np.sum((a - a.mean()) ** 2)), 4)


def test_test_metrics_recomputed_from_returned_points(client):
    d = client.get(URL).json()["data"]
    pts = d["testPredictions"]
    a = np.array([x["actual"] for x in pts])
    p = np.array([x["predicted"] for x in pts])
    b = np.array([x["baseline"] for x in pts])
    assert d["metrics"]["rmse"] == pytest.approx(float(np.sqrt(np.mean((p - a) ** 2))), rel=1e-3)
    assert d["baselineComparison"]["baseline"]["rmse"] == pytest.approx(float(np.sqrt(np.mean((b - a) ** 2))), rel=1e-3)


def test_baseline_comparison_fields(client):
    c = client.get(URL).json()["data"]["baselineComparison"]
    assert isinstance(c["modelBeatsBaselineRmse"], bool)
    assert {"rmseImprovementPct", "maeImprovementPct"} <= set(c)


def test_invalid_symbol_format_is_422(client):
    assert client.get("/api/stocks/$$$/predictive/linear-regression").status_code == 422


def test_unknown_symbol_is_404_with_envelope(client):
    r = client.get("/api/stocks/ZZZZ/predictive/linear-regression")
    assert r.status_code == 404
    assert r.json()["success"] is False and r.json()["data"] is None


def test_insufficient_history_is_422(client):
    client.state["df"] = make_ohlcv(60)
    r = client.get(URL + "?period=6mo")
    assert r.status_code == 422 and "at least" in r.json()["message"]


def test_short_but_sufficient_history_warns(client):
    client.state["df"] = make_ohlcv(180)
    r = client.get(URL + "?period=6mo")
    assert r.status_code == 200
    assert any("recommended" in w for w in r.json()["data"]["warnings"])


def test_stale_data_warns(client):
    client.state["df"] = make_ohlcv(400, end=pd.Timestamp.now().normalize() - pd.Timedelta(days=60))
    w = client.get(URL).json()["data"]["warnings"]
    assert any("stale" in x for x in w)


def test_provider_exception_is_502(client, monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("yahoo down")

    monkeypatch.setattr(yfinance_client, "fetch_price_history_range", boom)
    assert client.get(URL).status_code == 502


def test_no_company_info_still_works(client):
    client.state["info"] = None
    d = client.get(URL).json()["data"]
    assert d["companyName"] is None and len(d["forecast"]) == 5


def test_poor_model_warns_when_baseline_not_beaten():
    # pure noise: a regression cannot beat persistence materially
    out = lr.run_linear_regression(
        lr.normalize_ohlcv(make_ohlcv(500, seed=7)), symbol="X", period="2y",
        forecast_days=3, test_fraction=0.2,
    )
    if out.baseline_comparison.model_beats_baseline_rmse is False:
        assert any("baseline" in w for w in out.warnings)
    assert out.disclaimer


# ---------------------------------------------------------------------------
# All stocks at once: GET /api/stocks/predictive/linear-regression
# ---------------------------------------------------------------------------

import types  # noqa: E402

from app.database import get_db  # noqa: E402
from app.scanners import data as scanner_data  # noqa: E402
from app.scanners import universe as scanner_universe  # noqa: E402
from app.services import cache  # noqa: E402

LIST_URL = "/api/stocks/predictive/linear-regression"


def rows_from(df):
    return [
        types.SimpleNamespace(date=i.date(), open=r.Open, high=r.High, low=r.Low, close=r.Close, volume=r.Volume)
        for i, r in df.iterrows()
    ]


@pytest.fixture
def list_client(monkeypatch):
    members = [
        types.SimpleNamespace(symbol=s, name=f"{s} Inc", sector=sec, industry="X")
        for s, sec in (("AAA", "Tech"), ("BBB", "Energy"), ("CCC", "Tech"), ("DDD", "Tech"))
    ]

    async def fake_universe(db, key):
        return members

    async def fake_prices(db, symbols):
        out = {
            "AAA": rows_from(make_ohlcv(500, seed=1)),
            "BBB": rows_from(make_ohlcv(500, seed=2)),
            "CCC": rows_from(make_ohlcv(40, seed=3)),  # too short
            "DDD": [],  # nothing stored
        }
        return {s: out[s] for s in symbols}

    async def passthrough(key, fn, ttl=None):
        return await fn()

    monkeypatch.setattr(scanner_universe, "get_stock_universe", fake_universe)
    monkeypatch.setattr(scanner_data, "load_prices_for_symbols", fake_prices)
    monkeypatch.setattr(cache, "get_or_compute", passthrough)
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(stocks_predictive.router, prefix="/api")

    async def fake_db():
        yield None

    app.dependency_overrides[get_db] = fake_db
    return TestClient(app)


def test_all_stocks_returned_in_one_call(list_client):
    r = list_client.get(LIST_URL + "?forecast_days=3")
    assert r.status_code == 200
    d = r.json()["data"]
    assert [x["symbol"] for x in d["results"]] == ["AAA", "BBB"]
    assert d["universeSize"] == 4 and d["forecastHorizonDays"] == 3
    row = d["results"][0]
    assert len(row["forecast"]) == 3 and row["companyName"] == "AAA Inc" and row["sector"] == "Tech"
    assert {"r2", "mae", "rmse"} <= set(row["metrics"])
    assert "expectedChangePct" in row and "modelBeatsBaselineRmse" in row
    assert "historicalData" not in row and "testPredictions" not in row  # compact rows
    assert set(d["unavailableSymbols"]) == {"CCC", "DDD"}
    assert "disclaimer" in d


def test_list_matches_single_symbol_result(list_client):
    row = list_client.get(LIST_URL).json()["data"]["results"][0]
    full = lr.run_linear_regression(
        lr.normalize_ohlcv(make_ohlcv(500, seed=1)), symbol="AAA", period="x", forecast_days=5, test_fraction=0.2
    )
    assert row["metrics"]["rmse"] == full.metrics.rmse
    assert row["forecastEndClose"] == full.forecast[-1].predicted_close


def test_list_filters_sort_and_paging(list_client):
    assert [x["symbol"] for x in list_client.get(LIST_URL + "?sector=energy").json()["data"]["results"]] == ["BBB"]
    desc = list_client.get(LIST_URL + "?sort_by=symbol&order=desc").json()["data"]["results"]
    assert [x["symbol"] for x in desc] == ["BBB", "AAA"]
    paged = list_client.get(LIST_URL + "?limit=1&offset=1").json()["data"]
    assert [x["symbol"] for x in paged["results"]] == ["BBB"] and paged["filtersApplied"]["totalMatched"] == 2


def test_list_validation_and_unknown_universe(list_client):
    assert list_client.get(LIST_URL + "?forecast_days=99").status_code == 422
    assert list_client.get(LIST_URL + "?sort_by=bogus").status_code == 422
    assert list_client.get(LIST_URL + "?universe=nope").status_code == 404


def test_single_symbol_route_still_works_next_to_list_route(client):
    assert client.get(URL).status_code == 200
