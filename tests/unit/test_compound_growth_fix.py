"""
Compound Growth Calculator in GET /api/etfs/{symbol}/strategies/quantitative_set3.

Root cause of the old "compoundGrowthCalculator: null": it is an OPT-IN strategy (not part of the
default selection) and the response gave no hint why the field was null. These tests pin the
explicit behaviour: the reason is reported, valid inputs are calculated, missing inputs say which
parameters are needed.
"""

import os

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://u:p@localhost:5432/test")
os.environ.setdefault("EODHD_API_TOKEN", "test")

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.database import get_db  # noqa: E402
from app.exceptions import register_exception_handlers  # noqa: E402
from app.routers import strategies_set3  # noqa: E402

BASE = "/api/etfs/VOO/strategies/quantitative_set3"
CG = "compound_growth_calculator"


@pytest.fixture
def client():
    async def no_db():
        yield None

    app = FastAPI()
    register_exception_handlers(app)
    app.dependency_overrides[get_db] = no_db
    app.include_router(strategies_set3.router, prefix="/api")
    return TestClient(app, raise_server_exceptions=False)


def test_still_registered_as_an_etf_quantitative_strategy(client):
    d = client.get(BASE + f"?strategies={CG}&cg_initial_investment=1000").json()["data"]
    assert CG in [s["key"] for s in d["registeredStrategies"]]
    assert d["category"] == "quantitative"


def test_default_call_explains_why_the_calculator_is_null(client):
    d = client.get(BASE).json()["data"]
    assert d["strategies"]["compoundGrowthCalculator"] is None
    reason = d["unavailable"][CG]
    assert "opt-in" in reason and f"strategies={CG}" in reason and "cg_initial_investment" in reason


def test_valid_inputs_return_real_calculated_results(client):
    r = client.get(
        BASE + f"?strategies={CG}&cg_initial_investment=10000&cg_annual_contribution=1200"
        "&cg_annual_return=7&cg_years=10&cg_contribution_frequency=monthly&cg_compounding_frequency=monthly"
    )
    assert r.status_code == 200
    d = r.json()["data"]
    s = d["strategies"]["compoundGrowthCalculator"]["summary"]
    assert s["initialInvestment"] == 10000 and s["additionalContributions"] == 12000
    assert s["totalContributions"] == 22000  # total invested
    assert s["finalValue"] == pytest.approx(37405.09, abs=0.01)  # projected value
    assert s["totalGrowth"] == pytest.approx(s["finalValue"] - 22000, abs=0.01)  # estimated gains
    assert CG not in d["unavailable"] and r.json()["message"] is None


def test_missing_required_inputs_are_named_not_silent(client):
    r = client.get(BASE + f"?strategies={CG}")
    d = r.json()["data"]
    msg = d["unavailable"][CG]
    assert "cg_initial_investment" in msg and "cg_annual_contribution" in msg
    assert CG in r.json()["message"]
    # one of them is enough
    ok = client.get(BASE + f"?strategies={CG}&cg_annual_contribution=500").json()["data"]
    assert CG not in ok["unavailable"]


def test_invalid_parameter_values_are_rejected(client):
    assert client.get(BASE + f"?strategies={CG}&cg_years=0").status_code == 422
    assert client.get(BASE + f"?strategies={CG}&cg_annual_return=-100").status_code == 422


def test_selecting_another_strategy_leaves_the_response_unchanged(client):
    d = client.get(BASE + "?strategies=asymmetric_volatility_persistence").json()["data"]
    assert CG not in d["unavailable"]
