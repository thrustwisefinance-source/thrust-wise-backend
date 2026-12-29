"""Money Flow Divergence: pure calculation with synthetic M2 / S&P 500 series."""
import datetime

import pandas as pd
import pytest

from app.strategies.set_3_strategies.quantitative_models import money_flow_divergence as mfd
from app.strategies.set_3_strategies.schemas.quantitative import MoneyFlowDivergenceParams

TODAY = datetime.date(2026, 12, 28)


def _monthly(start, n, first, step):
    idx = pd.period_range(start, periods=n, freq="M")
    return pd.Series([first * (1 + step) ** i for i in range(n)], index=idx)


def test_divergence_equals_m2_growth_minus_sp500_growth():
    m2 = _monthly("2020-01", 60, 100.0, 0.01)   # ~12.68% / 12 months
    sp = _monthly("2020-01", 60, 100.0, 0.005)  # ~6.17% / 12 months
    res = mfd.build_result("VOO", MoneyFlowDivergenceParams(lookback_years=5), m2, sp, None, today=TODAY)
    assert res.calculation_status == "ok"
    exp = ((1.01 ** 12) - (1.005 ** 12)) * 100
    assert res.current.divergence_pct == pytest.approx(exp, abs=1e-2)
    assert res.current.signal == "liquidity_exceeds_market"
    assert res.current.liquidity_exceeds_market is True
    assert res.episodes and res.episodes[-1].ongoing


def test_threshold_and_period_are_configurable():
    m2 = _monthly("2020-01", 60, 100.0, 0.01)
    sp = _monthly("2020-01", 60, 100.0, 0.005)
    p = MoneyFlowDivergenceParams(growth_period_months=3, divergence_threshold_pct=50, lookback_years=5)
    res = mfd.build_result("VOO", p, m2, sp, None, today=TODAY)
    assert res.current.signal == "balanced"
    assert res.current.divergence_pct == pytest.approx(((1.01 ** 3) - (1.005 ** 3)) * 100, abs=1e-2)


def test_benchmark_is_sp500_not_the_etf():
    m2 = _monthly("2020-01", 60, 100.0, 0.01)
    sp = _monthly("2020-01", 60, 100.0, 0.005)
    etf = _monthly("2020-01", 60, 100.0, 0.02)
    res = mfd.build_result("QQQ", MoneyFlowDivergenceParams(lookback_years=5), m2, sp, etf, today=TODAY)
    assert res.current.sp500_growth_pct == pytest.approx(((1.005 ** 12) - 1) * 100, abs=1e-2)
    assert res.etf_context.etf_growth_pct == pytest.approx(((1.02 ** 12) - 1) * 100, abs=1e-2)


def test_in_progress_month_is_dropped():
    idx = pd.to_datetime(["2026-10-30", "2026-11-27", "2026-12-15"])
    s = mfd.month_end_levels(pd.Series([1.0, 2.0, 3.0], index=idx), TODAY)
    assert [str(p) for p in s.index] == ["2026-10", "2026-11"]


def test_insufficient_history_is_unavailable_not_error():
    m2 = _monthly("2026-01", 5, 100.0, 0.01)
    sp = _monthly("2026-01", 5, 100.0, 0.01)
    res = mfd.build_result("VOO", MoneyFlowDivergenceParams(), m2, sp, None, today=TODAY)
    assert res.calculation_status == "unavailable"
    assert res.current is None


def test_parse_m2_csv_skips_missing_values():
    csv = "observation_date,M2SL\n2025-01-01,100.5\n2025-02-01,.\n2025-03-01,102.0\n"
    s = mfd.parse_m2_csv(csv, "M2SL")
    assert len(s) == 2


# ---------------------------------------------------------------- endpoint (reuses the Set 3 test app)
from tests.unit.test_strategy_set3 import Q, env  # noqa: E402,F401


def _patch_fetchers(env):
    m2 = _monthly("2016-01", 130, 100.0, 0.008)
    daily = pd.Series(
        [100 * 1.004 ** (i / 21) for i in range(2800)],
        index=pd.bdate_range(end="2026-12-24", periods=2800),
    )

    async def fake_m2(series, start):
        return m2

    async def fake_sp(start, end):
        return daily

    env.monkeypatch.setattr(mfd, "fetch_m2", fake_m2)
    env.monkeypatch.setattr(mfd, "fetch_sp500", fake_sp)


def test_endpoint_is_opt_in_and_uses_sp500_not_the_etf(env):
    default = env.get(Q).json()["data"]
    assert default["strategies"]["moneyFlowDivergence"] is None
    _patch_fetchers(env)
    r = env.get(Q + "?strategies=money_flow_divergence&mfd_growth_period_months=6&mfd_divergence_threshold_pct=2")
    assert r.status_code == 200, r.text
    res = r.json()["data"]["strategies"]["moneyFlowDivergence"]
    assert res["calculationStatus"] == "ok" and res["parameters"]["growthPeriodMonths"] == 6
    assert res["current"]["signal"] in ("liquidity_exceeds_market", "balanced", "market_exceeds_liquidity")
    assert "S&P 500" in res["dataSources"]["sp500"] or "GSPC" in res["dataSources"]["sp500"]
    assert res["history"] and res["summary"]["observations"] > 12


def test_endpoint_reports_provider_failure_without_an_error_status(env):
    async def boom(series, start):
        raise mfd.MfdDataError("M2 data (M2SL) could not be retrieved from FRED.")

    env.monkeypatch.setattr(mfd, "fetch_m2", boom)
    r = env.get(Q + "?strategies=money_flow_divergence")
    assert r.status_code == 200
    d = r.json()["data"]
    assert d["strategies"]["moneyFlowDivergence"]["calculationStatus"] == "unavailable"
    assert "FRED" in d["unavailable"]["money_flow_divergence"]
