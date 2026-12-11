"""
Tests for the Compound Growth Calculator
(GET /api/etfs/quantitative_set3/compound_growth).

Results are checked against closed-form future-value formulas. No database, no network.
"""

import os

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://u:p@localhost:5432/test")
os.environ.setdefault("EODHD_API_TOKEN", "test")

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from app.exceptions import register_exception_handlers  # noqa: E402
from app.routers import strategies_set3  # noqa: E402
from app.schemas.common import ApiResponse  # noqa: E402
from app.strategies.set_3_strategies.quantitative_models import compound_growth as cg  # noqa: E402
from app.strategies.set_3_strategies.schemas.quantitative import (  # noqa: E402
    CompoundGrowthParams,
    CompoundGrowthResult,
)


def calc(**kw):
    kw.setdefault("years", 10)
    return cg.calculate(CompoundGrowthParams(**kw))


def fv_lump(p, r, n_years, m=1):
    return p * (1 + r / m) ** (m * n_years)


def fv_annuity(pmt_per_period, rate_per_period, n_periods, due=False):
    f = ((1 + rate_per_period) ** n_periods - 1) / rate_per_period
    return pmt_per_period * f * ((1 + rate_per_period) if due else 1)


# ---------------------------------------------------------------------------
# Core projections
# ---------------------------------------------------------------------------


def test_zero_contributions_lump_sum():
    r = calc(initial_investment=100_000, annual_return=7)
    assert r.summary.final_value == pytest.approx(fv_lump(100_000, 0.07, 10), abs=0.01)
    assert r.summary.final_value == pytest.approx(196_715.14, abs=0.01)
    assert r.summary.additional_contributions == 0 and r.summary.total_contributions == 100_000
    assert r.summary.total_growth == pytest.approx(96_715.14, abs=0.01)


def test_zero_initial_investment_with_contributions():
    r = calc(initial_investment=0, annual_contribution=10_000, annual_return=7)
    assert r.summary.final_value == pytest.approx(fv_annuity(10_000, 0.07, 10), abs=0.01)
    assert r.summary.final_value == pytest.approx(138_164.48, abs=0.01)
    assert r.summary.total_contributions == 100_000 and r.summary.initial_investment == 0


def test_contributions_enabled_with_initial_investment():
    r = calc(initial_investment=100_000, annual_contribution=10_000, annual_return=7)
    expected = fv_lump(100_000, 0.07, 10) + fv_annuity(10_000, 0.07, 10)
    assert r.summary.final_value == pytest.approx(expected, abs=0.01)
    assert r.summary.total_contributions == 200_000
    assert r.summary.total_growth == pytest.approx(expected - 200_000, abs=0.01)
    assert r.summary.growth_to_contribution_ratio == pytest.approx((expected - 200_000) / 200_000, abs=1e-3)


def test_nothing_invested_is_valid_and_warned():
    r = calc(initial_investment=0, annual_contribution=0)
    assert r.summary.final_value == 0 and r.summary.total_growth == 0
    assert r.summary.growth_share_pct is None and r.summary.growth_to_contribution_ratio is None
    assert any("Nothing is invested" in w for w in r.warnings)
    assert all(row.end_balance == 0 for row in r.yearly_balances)


def test_zero_return_is_linear():
    r = calc(initial_investment=1_000, annual_contribution=600, annual_return=0, years=5)
    assert r.summary.final_value == pytest.approx(1_000 + 3_000)
    assert r.summary.total_growth == pytest.approx(0, abs=1e-6)


def test_negative_return_shrinks_the_balance():
    r = calc(initial_investment=10_000, annual_return=-5, years=10)
    assert r.summary.final_value == pytest.approx(10_000 * 0.95**10, abs=0.01)
    assert r.summary.total_growth < 0


# ---------------------------------------------------------------------------
# Compounding and contribution frequencies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("freq,m", [("annual", 1), ("semi_annual", 2), ("quarterly", 4),
                                    ("monthly", 12), ("daily", 365)])
def test_compounding_frequencies_lump_sum(freq, m):
    r = calc(initial_investment=10_000, annual_return=7, compounding_frequency=freq)
    assert r.summary.final_value == pytest.approx(fv_lump(10_000, 0.07, 10, m), abs=0.01)
    assert r.summary.effective_annual_return_pct == pytest.approx(((1 + 0.07 / m) ** m - 1) * 100, abs=1e-3)


def test_more_frequent_compounding_gives_a_higher_value():
    values = [calc(initial_investment=10_000, compounding_frequency=f).summary.final_value
              for f in ("annual", "semi_annual", "quarterly", "monthly", "daily")]
    assert values == sorted(values) and len(set(values)) == 5


def test_monthly_contributions_monthly_compounding_match_the_annuity_formula():
    r = calc(annual_contribution=12_000, annual_return=6, contribution_frequency="monthly",
             compounding_frequency="monthly")
    assert r.summary.final_value == pytest.approx(fv_annuity(1_000, 0.06 / 12, 120), abs=0.01)
    assert r.summary.total_contributions == 120_000


def test_contribution_and_compounding_frequencies_need_not_align():
    # quarterly payments, monthly compounding: 40 payments of 2,500 / 4 ... checked by brute force
    p, r_, n = 10_000, 0.08, 10
    bal, contrib = 0.0, p / 4
    for month in range(1, n * 12 + 1):
        bal *= 1 + r_ / 12
        if month % 3 == 0:
            bal += contrib
    out = calc(annual_contribution=p, annual_return=8, contribution_frequency="quarterly",
               compounding_frequency="monthly")
    assert out.summary.final_value == pytest.approx(bal, abs=0.01)


def test_deposits_between_compounding_dates_earn_interest_only_for_the_time_invested():
    # annual compounding, monthly payments: equivalent to the effective monthly rate (1.07)^(1/12)-1
    out = calc(annual_contribution=6_000, annual_return=7, contribution_frequency="monthly",
               compounding_frequency="annual")
    i = 1.07 ** (1 / 12) - 1
    assert out.summary.final_value == pytest.approx(fv_annuity(500, i, 120), abs=0.01)
    # between "all deposits at year end" and "all deposits at year start (a full year of interest)"
    assert fv_annuity(6_000, 0.07, 10) < out.summary.final_value < fv_annuity(6_000, 0.07, 10, due=True)


def test_daily_compounding_with_monthly_contributions_is_exact():
    out = calc(annual_contribution=1_200, annual_return=5, contribution_frequency="monthly",
               compounding_frequency="daily", years=2)
    assert out.summary.total_contributions == 2_400
    assert out.summary.final_value > 2_400
    assert out.yearly_balances[-1].end_balance == out.summary.final_value


def test_payments_at_the_start_of_the_period_earn_one_more_period_of_interest():
    end = calc(annual_contribution=10_000, annual_return=7, contribution_timing="end")
    start = calc(annual_contribution=10_000, annual_return=7, contribution_timing="start")
    assert start.summary.final_value == pytest.approx(fv_annuity(10_000, 0.07, 10, due=True), abs=0.01)
    assert start.summary.final_value == pytest.approx(end.summary.final_value * 1.07, abs=0.01)
    assert start.summary.total_contributions == end.summary.total_contributions == 100_000


# ---------------------------------------------------------------------------
# Year by year, growth vs contributed capital
# ---------------------------------------------------------------------------


def test_year_by_year_balances_are_consistent():
    r = calc(initial_investment=5_000, annual_contribution=2_400, annual_return=6, years=8,
             contribution_frequency="monthly", compounding_frequency="monthly")
    rows = r.yearly_balances
    assert [x.year for x in rows] == list(range(1, 9))
    assert rows[0].start_balance == 5_000
    for prev, cur in zip(rows, rows[1:]):
        assert cur.start_balance == pytest.approx(prev.end_balance, abs=0.011)
    for x in rows:
        assert x.end_balance == pytest.approx(x.start_balance + x.contributions + x.growth, abs=0.02)
        assert x.contributions == pytest.approx(2_400, abs=0.01)
        assert x.cumulative_growth == pytest.approx(x.end_balance - x.cumulative_contributions, abs=0.02)
    assert rows[-1].end_balance == r.summary.final_value
    assert rows[-1].cumulative_contributions == r.summary.total_contributions
    assert rows[-1].growth_share_pct == pytest.approx(
        (r.summary.final_value - r.summary.total_contributions) / r.summary.final_value * 100, abs=0.01)
    assert [x.end_balance for x in rows] == sorted(x.end_balance for x in rows)


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


def test_target_reached_within_the_duration():
    r = calc(initial_investment=100_000, annual_return=7, target_amount=150_000, years=10)
    assert r.target.status == "reached" and r.target.reached_within_duration is True
    assert r.target.years_required == 6.0  # 100000 * 1.07^6 = 150,073
    assert r.target.shortfall_at_end_of_duration == 0


def test_target_reached_only_after_the_chosen_duration():
    r = calc(initial_investment=100_000, annual_return=7, target_amount=200_000, years=10)
    assert r.target.status == "reached_after_duration"
    assert r.target.years_required == 11.0  # 1.07^10 = 1.967 < 2 <= 1.07^11
    assert r.target.reached_within_duration is False
    assert r.target.shortfall_at_end_of_duration == pytest.approx(200_000 - 196_715.14, abs=0.01)
    assert r.summary.final_value == pytest.approx(196_715.14, abs=0.01)  # final value is still at 10 years


def test_years_required_has_the_resolution_of_the_compounding_schedule():
    r = calc(initial_investment=100_000, annual_return=7, target_amount=200_000, years=15,
             compounding_frequency="monthly")
    assert r.target.status == "reached" and r.target.years_required == pytest.approx(10.0)  # 120 months


def test_years_required_with_contributions():
    r = calc(initial_investment=0, annual_contribution=10_000, annual_return=7, target_amount=100_000, years=20)
    n = next(k for k in range(1, 100) if fv_annuity(10_000, 0.07, k) >= 100_000)
    assert r.target.years_required == float(n) and r.target.status == "reached"


def test_target_not_reachable():
    flat = calc(initial_investment=10_000, annual_return=0, target_amount=20_000)
    assert flat.target.status == "not_reachable" and flat.target.years_required is None
    assert "cannot be reached" in flat.target.message
    falling = calc(initial_investment=10_000, annual_return=-3, target_amount=20_000)
    assert falling.target.status == "not_reachable"
    tiny = calc(initial_investment=0, annual_contribution=1_000, annual_return=7, target_amount=1e12)
    assert tiny.target.status == "not_reachable"  # not even in 100 years
    assert tiny.target.shortfall_at_end_of_duration > 0


def test_target_already_reached_by_the_initial_investment():
    r = calc(initial_investment=50_000, target_amount=40_000)
    assert r.target.status == "already_reached" and r.target.years_required == 0.0


def test_no_target_status():
    r = calc(initial_investment=1_000)
    assert r.target.status == "no_target" and r.target.target_amount is None and r.target.years_required is None


# ---------------------------------------------------------------------------
# Scenario comparison and input validation
# ---------------------------------------------------------------------------


def test_scenario_comparison():
    r = calc(initial_investment=10_000, annual_contribution=1_000, annual_return=7, compare_returns=[5, 9],
             target_amount=50_000, years=20)
    assert [s.annual_return_pct for s in r.scenarios] == [7, 5, 9]
    assert r.scenarios[1].final_value < r.scenarios[0].final_value < r.scenarios[2].final_value
    assert r.scenarios[0].final_value == r.summary.final_value
    assert r.scenarios[2].years_required_for_target <= r.scenarios[1].years_required_for_target
    assert calc(initial_investment=1).scenarios == []


@pytest.mark.parametrize("bad", [
    {"initial_investment": -1}, {"annual_contribution": -5}, {"years": 0}, {"years": 101},
    {"annual_return": -100}, {"annual_return": 101}, {"target_amount": 0}, {"target_amount": -3},
    {"compounding_frequency": "weekly"}, {"contribution_frequency": "daily"},
    {"contribution_timing": "middle"}, {"compare_returns": [1, 2, 3, 4, 5, 6]},
    {"compare_returns": [-100]},
])
def test_invalid_inputs_are_rejected(bad):
    with pytest.raises(ValidationError):
        CompoundGrowthParams(**{"years": 10, **bad})


# ---------------------------------------------------------------------------
# HTTP: integrated into the existing quantitative_set3 endpoint (opt-in strategy, cg_* params)
# ---------------------------------------------------------------------------

BASE = "/api/etfs/VOO/strategies/quantitative_set3"
URL = BASE + "?strategies=compound_growth_calculator"


@pytest.fixture
def client():
    from app.database import get_db

    async def no_db():
        yield None  # the calculator never touches the database

    app = FastAPI()
    register_exception_handlers(app)
    app.dependency_overrides[get_db] = no_db
    app.include_router(strategies_set3.router, prefix="/api")
    return TestClient(app, raise_server_exceptions=False)


def cg_of(resp):
    return resp.json()["data"]["strategies"]["compoundGrowthCalculator"]


def test_no_standalone_compound_growth_endpoint_exists(client):
    assert client.get("/api/etfs/quantitative_set3/compound_growth").status_code in (404, 422)
    paths = {r.path for r in strategies_set3.router.routes}
    assert not any("compound_growth" in p for p in paths)


def test_endpoint_runs_the_calculator_inside_quantitative_set3_without_price_data(client):
    r = client.get(URL + "&cg_initial_investment=100000&cg_annual_return=7&cg_annual_contribution=10000&cg_years=10")
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    cg = d["strategies"]["compoundGrowthCalculator"]
    assert cg["summary"]["finalValue"] == pytest.approx(334_879.62, abs=0.01)
    assert cg["strategyId"] == "compound_growth_calculator" and cg["symbol"] is None
    assert cg["category"] == "quantitative" and cg["subcategory"] == "Financial Projection"
    assert cg["calculationStatus"] == "ok"
    for field in ("summary", "target", "yearlyBalances", "scenarios", "parameters", "assumptions", "disclaimer"):
        assert field in cg, field
    assert len(cg["yearlyBalances"]) == 10 and cg["target"]["status"] == "no_target"
    # only the selected strategy ran; the existing ones are untouched / absent
    assert d["strategies"]["randomizedInvestmentSimulation"] is None and d["unavailable"] == {}
    assert d["category"] == "quantitative"
    assert "compound_growth_calculator" in [x["key"] for x in d["registeredStrategies"]]


def test_default_call_does_not_run_the_calculator(client):
    assert strategies_set3._select(None) == [
        k for k in strategies_set3.QUANTITATIVE_SET3_STRATEGY_KEYS if k not in strategies_set3.OPT_IN_STRATEGY_KEYS]
    assert strategies_set3._select("compound_growth_calculator") == ["compound_growth_calculator"]


def test_endpoint_defaults_allow_zero_initial_and_zero_contribution(client):
    r = client.get(URL)
    assert r.status_code == 200 and cg_of(r)["summary"]["finalValue"] == 0


def test_endpoint_target_scenarios_and_frequencies(client):
    r = client.get(URL + "&cg_initial_investment=0&cg_annual_contribution=12000&cg_annual_return=6&cg_years=30"
                   "&cg_target_amount=500000&cg_contribution_frequency=monthly&cg_compounding_frequency=monthly"
                   "&cg_compare_returns=4,8")
    d = cg_of(r)
    assert d["target"]["status"] == "reached" and d["target"]["yearsRequired"] < 30
    assert [s["annualReturnPct"] for s in d["scenarios"]] == [6.0, 4.0, 8.0]
    assert r.json()["message"] == d["target"]["message"]
    assert d["parameters"]["contributionFrequency"] == "monthly"


def test_endpoint_reports_an_unreachable_target(client):
    r = client.get(URL + "&cg_initial_investment=1000&cg_annual_return=0&cg_target_amount=5000&cg_years=5")
    assert r.status_code == 200 and cg_of(r)["target"]["status"] == "not_reachable"


@pytest.mark.parametrize("query", [
    "cg_initial_investment=-1", "cg_years=0", "cg_years=101", "cg_annual_return=-100", "cg_annual_return=abc",
    "cg_compounding_frequency=weekly", "cg_contribution_frequency=daily", "cg_contribution_timing=mid",
    "cg_target_amount=0", "cg_compare_returns=5,x", "cg_compare_returns=1,2,3,4,5,6", "cg_compare_returns=-150",
])
def test_endpoint_rejects_invalid_inputs_with_the_422_envelope(client, query):
    r = client.get(URL + "&" + query)
    assert r.status_code == 422 and r.json()["success"] is False and r.json()["data"] is None


def test_endpoint_is_get_only(client):
    assert client.post(URL, json={}).status_code == 405


def test_unknown_symbol_still_404s_like_every_strategy_route(client):
    assert client.get("/api/etfs/NOPE/strategies/quantitative_set3?strategies=compound_growth_calculator").status_code == 404
