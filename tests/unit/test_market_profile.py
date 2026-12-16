"""Tests for the Market Profile technical strategy (part of technical_set3)."""

import os

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://u:p@localhost:5432/test")
os.environ.setdefault("EODHD_API_TOKEN", "test")

import datetime  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from app.schemas.strategy_set3 import (  # noqa: E402
    MARKET_PROFILE_ID,
    MarketProfileParams,
    MarketProfileResult,
    TechnicalSet3Strategies,
)
from app.strategies.set_3_strategies import CATEGORY_REGISTRIES, technical  # noqa: E402
from app.strategies.set_3_strategies.common import Set3Context  # noqa: E402

NOW = datetime.datetime(2026, 3, 10, 18, 0, tzinfo=datetime.timezone.utc)
ET = "America/New_York"


def make_bars(days=("2026-03-05",), interval=5, spec=None):
    """Regular-hours bars. spec(i, n) -> (low, high, volume)."""
    frames = []
    for day in days:
        idx = pd.date_range(f"{day} 09:30", f"{day} 15:59", freq=f"{interval}min", tz=ET)
        n = len(idx)
        rows = [spec(i, n) if spec else (99.0, 101.0, 1000.0) for i in range(n)]
        lo = np.array([r[0] for r in rows])
        hi = np.array([r[1] for r in rows])
        frames.append(pd.DataFrame(
            {"Open": (lo + hi) / 2, "High": hi, "Low": lo, "Close": (lo + hi) / 2,
             "Volume": [r[2] for r in rows]}, index=idx))
    return pd.concat(frames)


def build(bars, **params):
    p = MarketProfileParams(**params)
    ctx = Set3Context(symbol="VOO", prices=pd.DataFrame(), params=p)
    return technical.build_market_profile(ctx, bars, now=NOW.astimezone(pd.Timestamp("2026-03-10", tz=ET).tz))


def test_registered_in_existing_technical_registry_and_schema():
    assert MARKET_PROFILE_ID in CATEGORY_REGISTRIES["technical"]
    assert CATEGORY_REGISTRIES["technical"][MARKET_PROFILE_ID].category == "technical"
    assert "market_profile" in TechnicalSet3Strategies.model_fields
    assert not CATEGORY_REGISTRIES["technical"][MARKET_PROFILE_ID].cacheable(None)


def test_poc_value_area_and_totals():
    # price drifts from 100 up to 104 with most volume at 102
    def spec(i, n):
        mid = 100 + 4 * i / n
        vol = 5000.0 if 101.8 <= mid <= 102.2 else 500.0
        return (mid - 0.05, mid + 0.05, vol)

    out = build(make_bars(spec=spec), tick_size=0.5)
    MarketProfileResult.model_validate(out)  # camelCase-agnostic schema check below
    lv = out["levels"]
    assert 101.5 <= lv["poc"] <= 102.5
    assert lv["val"] <= lv["poc"] <= lv["vah"]
    assert lv["value_area_actual_pct"] >= 70.0
    vp = out["volume_profile"]
    assert sum(x["volume"] for x in vp) == pytest.approx(lv["total_volume"], rel=1e-9)
    assert sum(x["is_poc"] for x in vp) == 1
    in_va = [x for x in vp if x["in_value_area"]]
    assert min(x["price"] for x in in_va) == lv["val"] and max(x["price"] for x in in_va) == lv["vah"]
    assert [x["price"] for x in vp] == sorted((x["price"] for x in vp), reverse=True)


def test_value_area_algorithm_exact():
    w = np.array([1, 2, 10, 4, 3, 1, 0], dtype=float)  # total 21, 70% = 14.7
    poc, lo, hi = technical._value_area(w, 70.0)
    assert poc == 2
    # up pair (4+3=7) beats down pair (2+1=3) -> hi=4 acc=17 >= 14.7
    assert (lo, hi) == (2, 4)


def test_initial_balance_is_first_hour_only():
    def spec(i, n):
        if i < 12:  # first 60 minutes of 5m bars
            return (100.0, 102.0, 1000.0)
        return (95.0, 108.0, 1000.0)

    out = build(make_bars(spec=spec), tick_size=1.0)
    ib = out["levels"]["initial_balance"]
    assert (ib["low"], ib["high"], ib["range"]) == (100.0, 102.0, 2.0)
    assert ib["complete"] is True
    assert ib["extension_above"] == 6.0 and ib["extension_below"] == 5.0
    assert ib["start"].endswith("-04:00") or ib["start"].endswith("-05:00")


def test_tpo_profile_counts_30_minute_periods():
    out = build(make_bars(interval=5), tick_size=1.0)  # constant 99-101 range all day
    tpo = out["tpo_profile"]
    assert len(tpo) == 3  # 99, 100, 101
    assert all(t["tpo_count"] == 13 for t in tpo)  # 13 half-hour periods A..M
    assert tpo[0]["letters"] == "ABCDEFGHIJKLM"


def test_30m_interval_matches_tpo_periods():
    out = build(make_bars(interval=30), interval="30m", tick_size=1.0)
    assert out["tpo_profile"][0]["tpo_count"] == 13
    assert out["data_availability"]["bars_used"] == 13


def test_missing_intraday_data_is_explicit_not_fabricated():
    for bars in (None, pd.DataFrame()):
        out = build(bars)
        assert out["calculation_status"] == "unavailable"
        assert out["data_availability"]["status"] == "unavailable"
        assert out["levels"] is None and out["volume_profile"] == [] and out["tpo_profile"] == []
        assert "daily" in out["data_availability"]["reason"].lower()
        MarketProfileResult.model_validate(out)


def test_requested_session_not_in_data_lists_available_sessions():
    out = build(make_bars(), session_date=datetime.date(2026, 1, 2))
    assert out["data_availability"]["status"] == "unavailable"
    assert out["data_availability"]["sessions_available"] == ["2026-03-05"]


def test_multiple_sessions_default_latest_and_recent_summaries():
    out = build(make_bars(days=("2026-03-03", "2026-03-04", "2026-03-05")), recent_sessions=2)
    assert out["data_availability"]["session_date"] == "2026-03-05"
    assert [s["session_date"] for s in out["recent_sessions"]] == ["2026-03-04", "2026-03-03"]
    assert all(s["poc"] is not None for s in out["recent_sessions"])
    older = build(make_bars(days=("2026-03-03", "2026-03-04", "2026-03-05")),
                  session_date=datetime.date(2026, 3, 3), recent_sessions=0)
    assert older["data_availability"]["session_date"] == "2026-03-03" and older["recent_sessions"] == []


def test_no_volume_falls_back_to_tpo_basis_with_partial_status():
    out = build(make_bars(spec=lambda i, n: (99.0, 101.0, 0.0)), tick_size=1.0)
    assert out["levels"]["poc_basis"] == "tpo"
    assert out["data_availability"]["status"] == "partial"
    assert out["volume_profile"] == [] and out["tpo_profile"]


def test_in_progress_session_is_flagged_partial():
    bars = make_bars(days=("2026-03-10",))
    # "now" is 2026-03-10 11:00 ET -> session not complete
    ctx = Set3Context(symbol="VOO", prices=pd.DataFrame(), params=MarketProfileParams())
    now = pd.Timestamp("2026-03-10 11:00", tz=ET).to_pydatetime()
    out = technical.build_market_profile(ctx, bars, now=now)
    assert out["data_availability"]["session_complete"] is False
    assert out["data_availability"]["status"] == "partial"


def test_partial_first_hour_marks_ib_incomplete():
    bars = make_bars().iloc[:6]  # only 30 minutes
    out = build(bars)
    assert out["levels"]["initial_balance"]["complete"] is False


def test_too_fine_tick_size_is_unavailable_not_crash():
    out = build(make_bars(spec=lambda i, n: (50.0, 150.0, 1.0)), tick_size=0.01)
    assert out["data_availability"]["status"] == "unavailable"


def test_compute_uses_fetch_hook_and_degrades_when_provider_fails(monkeypatch):
    monkeypatch.setattr(technical, "_fetch_intraday", lambda s, i: make_bars())
    ctx = Set3Context(symbol="VOO", prices=pd.DataFrame(), params=MarketProfileParams(tick_size=1.0))
    assert technical.compute_market_profile(ctx)["data_availability"]["bars_used"] == 78
    monkeypatch.setattr(technical, "_fetch_intraday", lambda s, i: None)
    assert technical.compute_market_profile(ctx)["calculation_status"] == "unavailable"


def test_auto_tick_scales_with_range():
    assert technical._auto_tick(100.0, 103.0) == 0.05
    assert technical._auto_tick(100.0, 130.0) == 0.5
