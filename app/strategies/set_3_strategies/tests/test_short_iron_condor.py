"""
Tests for the Short Iron Condor (quantitative_set3, internal subtype ``options_based``):

    GET /api/etfs/{symbol}/strategies/quantitative_set3?strategies=short_iron_condor&ic_*

Pure payoff maths, strike validation, theoretical mode, market-quote mode (with a fake option
chain), missing bid/ask / missing chain handling and the HTTP contract. No network, no database.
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
from app.routers import strategies_set3  # noqa: E402
from app.schemas.common import ApiResponse  # noqa: E402
from app.schemas.strategies_set3 import QuantitativeSet3ExtendedResponse  # noqa: E402
from app.strategies.set_3_strategies.quantitative_models import short_iron_condor as ic  # noqa: E402
from app.strategies.set_3_strategies.schemas.quantitative import ShortIronCondorParams  # noqa: E402
from app.strategies.set_3_strategies.services import cache_service as strat_cache  # noqa: E402
from app.strategies.set_3_strategies.services import data_service  # noqa: E402
from app.strategies.set_3_strategies.services import option_data_service as ods  # noqa: E402

IC = "short_iron_condor"
URL = "/api/etfs/VOO/strategies/quantitative_set3?strategies=short_iron_condor"
THEORY = (
    "&ic_long_put_strike=90&ic_short_put_strike=95&ic_short_call_strike=105&ic_long_call_strike=110"
    "&ic_long_put_premium=0.5&ic_short_put_premium=1.5&ic_short_call_premium=1.4&ic_long_call_premium=0.4"
)
TODAY = data_service.utc_today()
EXP = (TODAY + datetime.timedelta(days=30)).isoformat()
EXP2 = (TODAY + datetime.timedelta(days=60)).isoformat()


def cond(lp=90, sp=95, sc=105, lc=110, credit=2.0):
    return ic.Condor(lp, sp, sc, lc, credit)


# ---------------------------------------------------------------------------
# Payoff maths
# ---------------------------------------------------------------------------


def test_net_credit_adds_short_premiums_and_subtracts_long_premiums():
    assert ic.net_credit(0.5, 1.5, 1.4, 0.4) == pytest.approx(2.0)
    assert ic.net_credit(1.0, 1.0, 1.0, 1.0) == 0
    assert ic.net_credit(2.0, 1.0, 1.0, 2.0) == pytest.approx(-2.0)  # a debit


def test_max_profit_max_loss_and_breakevens():
    c = cond()
    assert ic.max_loss_per_share(c) == pytest.approx(3.0)  # 5-wide wings - 2.0 credit
    assert ic.breakevens(c) == (93.0, 107.0)
    assert ic.pnl_per_share(c, 100) == pytest.approx(2.0)  # between the short strikes: full credit
    assert ic.pnl_per_share(c, 95) == pytest.approx(2.0) and ic.pnl_per_share(c, 105) == pytest.approx(2.0)


def test_profit_and_loss_at_expiration_across_the_range():
    c = cond()
    assert ic.pnl_per_share(c, 93) == pytest.approx(0) and ic.pnl_per_share(c, 107) == pytest.approx(0)
    assert ic.pnl_per_share(c, 90) == pytest.approx(-3.0) and ic.pnl_per_share(c, 50) == pytest.approx(-3.0)
    assert ic.pnl_per_share(c, 110) == pytest.approx(-3.0) and ic.pnl_per_share(c, 200) == pytest.approx(-3.0)
    assert ic.pnl_per_share(c, 92) == pytest.approx(-1.0) and ic.pnl_per_share(c, 108) == pytest.approx(-1.0)
    # the loss is flat beyond the long strikes and never worse than the maximum loss
    assert min(ic.pnl_per_share(c, s / 2) for s in range(1, 600)) == pytest.approx(-3.0)


def test_unequal_wings_use_the_wider_wing_for_the_maximum_loss():
    c = cond(lp=85, sp=95, sc=105, lc=108, credit=2.0)  # put wing 10, call wing 3
    assert ic.max_loss_per_share(c) == pytest.approx(8.0)
    assert ic.pnl_per_share(c, 60) == pytest.approx(-8.0)
    assert ic.pnl_per_share(c, 200) == pytest.approx(-1.0)  # call wing: 3 - 2 credit


@pytest.mark.parametrize("strikes", [(95, 90, 105, 110), (90, 95, 95, 110), (90, 90, 105, 110),
                                     (90, 95, 105, 105), (90, 106, 105, 110), (110, 105, 95, 90)])
def test_invalid_strike_ordering_is_rejected(strikes):
    with pytest.raises(ValueError, match="strike ordering"):
        ic.validate_strikes(*strikes)
    with pytest.raises(ValidationError, match="strike ordering"):
        ShortIronCondorParams(
            long_put_strike=strikes[0], short_put_strike=strikes[1],
            short_call_strike=strikes[2], long_call_strike=strikes[3],
        )


def test_partial_strikes_are_rejected_and_ordering_accepted():
    with pytest.raises(ValidationError, match="all four strikes"):
        ShortIronCondorParams(long_put_strike=90, short_put_strike=95)
    ShortIronCondorParams(long_put_strike=90, short_put_strike=95, short_call_strike=105, long_call_strike=110)


@pytest.mark.parametrize("bad", [{"contracts": 0}, {"multiplier": 0}, {"long_put_premium": -1},
                                 {"expiration": "2026/01/01"}, {"payoff_points": 3},
                                 {"short_distance_pct": 0}, {"pricing": "last"}])
def test_invalid_parameters_are_rejected(bad):
    with pytest.raises(ValidationError):
        ShortIronCondorParams(**bad)


# ---------------------------------------------------------------------------
# Quote -> premium (never fabricated)
# ---------------------------------------------------------------------------


def q(bid=None, ask=None, last=None, strike=100.0):
    return ods.OptionQuote(strike=strike, bid=bid, ask=ask, last_price=last)


def test_natural_pricing_sells_at_bid_and_buys_at_ask():
    assert ic.premium_from_quote(q(1.0, 1.2, 1.1), "sell", "natural")[:2] == (1.0, "market_bid")
    assert ic.premium_from_quote(q(1.0, 1.2, 1.1), "buy", "natural")[:2] == (1.2, "market_ask")
    assert ic.premium_from_quote(q(1.0, 1.2), "buy", "mid") == (1.1, "market_mid", None)


def test_missing_bid_ask_falls_back_to_last_price_with_a_note():
    prem, source, note = ic.premium_from_quote(q(0.0, 0.0, 0.8), "sell", "natural")
    assert (prem, source) == (0.8, "market_last") and "last traded" in note
    prem, source, _ = ic.premium_from_quote(q(None, 1.2, 0.8), "sell", "natural")
    assert (prem, source) == (0.8, "market_last")  # a sell needs a bid
    prem, source, note = ic.premium_from_quote(q(1.3, 1.0, 0.9), "buy", "natural")  # crossed market
    assert source == "market_last" and "crossed" in note


def test_no_price_at_all_returns_none_not_a_made_up_number():
    prem, source, note = ic.premium_from_quote(q(0.0, 0.0, 0.0), "buy", "natural")
    assert prem is None and source == "unavailable" and "no bid" in note
    assert ic.premium_from_quote(q(float("nan"), float("nan"), None), "sell", "mid")[0] is None


# ---------------------------------------------------------------------------
# Result assembly (theoretical)
# ---------------------------------------------------------------------------


def theory_params(**kw):
    base = dict(
        long_put_strike=90, short_put_strike=95, short_call_strike=105, long_call_strike=110,
        long_put_premium=0.5, short_put_premium=1.5, short_call_premium=1.4, long_call_premium=0.4,
    )
    base.update(kw)
    return ShortIronCondorParams(**base)


async def run_theory(**kw):
    spot = kw.pop("spot", 100.0)
    return await ic.run_short_iron_condor(
        "VOO", theory_params(**kw), spot=spot, spot_source="test", spot_as_of=None, today=TODAY
    )


@pytest.mark.asyncio
async def test_theoretical_result_has_every_required_figure():
    r = await run_theory(contracts=2)
    v = r.calculated_values
    assert r.calculation_status == "ok" and r.data_quality.data_basis == "theoretical_user_inputs"
    assert v.net_credit_per_share == 2.0 and v.net_credit == 400.0  # 2.0 x 100 x 2 contracts
    assert v.max_profit == 400.0 and v.max_loss == 600.0 and v.capital_at_risk == 600.0
    assert (v.lower_breakeven, v.upper_breakeven) == (93.0, 107.0)
    assert v.risk_reward_ratio == 1.5 and v.reward_risk_ratio == pytest.approx(0.6667, abs=1e-4)
    assert v.return_on_max_risk_pct == pytest.approx(66.67, abs=0.01)
    assert v.profit_loss_at_current_price == 400.0 and v.max_profit_range == [95.0, 105.0]
    assert [leg.leg for leg in r.legs] == ["long_put", "short_put", "short_call", "long_call"]
    assert [leg.action for leg in r.legs] == ["buy", "sell", "sell", "buy"]
    assert [leg.option_type for leg in r.legs] == ["put", "put", "call", "call"]
    assert all(leg.premium_source == "user_supplied" for leg in r.legs)
    assert "theoretical" in r.data_quality.theoretical_note.lower()
    assert r.warnings == [] and r.parameters.contracts == 2


@pytest.mark.asyncio
async def test_contract_multiplier_scales_all_money_figures():
    a = await run_theory(multiplier=100)
    b = await run_theory(multiplier=10, contracts=5)
    assert b.calculated_values.max_profit == pytest.approx(a.calculated_values.max_profit / 2)
    c = await run_theory(multiplier=1)
    assert c.calculated_values.max_profit == 2.0 and c.calculated_values.max_loss == 3.0


@pytest.mark.asyncio
async def test_payoff_curve_and_scenarios_match_the_formulas():
    r = await run_theory()
    by_price = {p.underlying_price: p.profit_loss for p in r.payoff_curve}
    assert by_price[93.0] == pytest.approx(0, abs=0.01) and by_price[107.0] == pytest.approx(0, abs=0.01)
    assert by_price[95.0] == 200.0 and by_price[105.0] == 200.0
    assert by_price[90.0] == -300.0 and by_price[110.0] == -300.0
    assert [p.underlying_price for p in r.payoff_curve] == sorted(by_price)
    assert min(by_price.values()) == -300.0 and max(by_price.values()) == 200.0
    sc = {s.label: s.profit_loss for s in r.scenarios}
    assert sc["Midpoint of the short strikes"] == 200.0 and sc["At the lower breakeven"] == pytest.approx(0, abs=0.01)


@pytest.mark.asyncio
async def test_net_debit_and_riskless_premiums_are_flagged():
    debit = await run_theory(long_put_premium=3.0, long_call_premium=3.0)  # credit = 3.0 - 6.0 < 0
    assert debit.calculated_values.is_net_credit is False and debit.calculated_values.return_on_max_risk_pct <= 0
    assert any("net DEBIT" in w for w in debit.warnings)
    riskless = await run_theory(short_put_premium=4.0, short_call_premium=4.0)  # credit 7.1 >= wing 5
    assert any("riskless" in w for w in riskless.warnings)
    assert riskless.calculated_values.risk_reward_ratio is None


@pytest.mark.asyncio
async def test_spot_outside_the_short_strikes_and_unequal_wings_warn():
    r = await run_theory(spot=120.0, long_put_strike=85)
    assert any("outside the short strikes" in w for w in r.warnings)
    assert any("unequal" in w for w in r.warnings)


@pytest.mark.asyncio
async def test_theoretical_mode_without_any_underlying_price_still_works():
    r = await run_theory(spot=None)
    assert r.calculation_status == "ok" and r.calculated_values.profit_loss_at_current_price is None
    assert r.contract.underlying_price is None


@pytest.mark.asyncio
async def test_expiration_in_the_past_is_reported_unavailable():
    r = await run_theory(expiration=(TODAY - datetime.timedelta(days=1)).isoformat())
    assert r.calculation_status == "unavailable" and "in the past" in r.data_availability.message


# ---------------------------------------------------------------------------
# Market mode (fake option chain)
# ---------------------------------------------------------------------------


def chain_frame(kind, strikes, spot=100.0, bids=None, asks=None, lasts=None):
    rows = []
    for k in strikes:
        dist = (spot - k) if kind == "put" else (k - spot)
        intrinsic_free = max(0.05, 2.0 - 0.18 * abs(dist) / 1.0 + 0.0 if dist < 0 else 0.05)
        mid = round(max(0.05, intrinsic_free), 2)
        rows.append({
            "strike": float(k), "bid": (bids or {}).get(k, round(mid - 0.02, 2)),
            "ask": (asks or {}).get(k, round(mid + 0.02, 2)), "lastPrice": (lasts or {}).get(k, mid),
            "volume": 10, "openInterest": 100, "impliedVolatility": 0.2,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def chain(monkeypatch):
    state = types.SimpleNamespace(
        expirations=[EXP, EXP2], calls=0, fail_chain=False,
        puts=chain_frame("put", range(80, 121, 5)), call_frame=chain_frame("call", range(80, 121, 5)),
    )

    async def exps(symbol):
        state.calls += 1
        return state.expirations

    async def option_chain(symbol, expiration):
        return None if state.fail_chain else {"calls": state.call_frame, "puts": state.puts}

    monkeypatch.setattr(ods.yfinance_client, "fetch_option_expirations", exps)
    monkeypatch.setattr(ods.yfinance_client, "fetch_option_chain", option_chain)
    return state


async def run_market(**kw):
    spot = kw.pop("spot", 100.0)
    return await ic.run_short_iron_condor(
        "VOO", ShortIronCondorParams(**kw), spot=spot, spot_source="latest stored adjusted close",
        spot_as_of="2026-12-08", today=TODAY,
    )


@pytest.mark.asyncio
async def test_market_mode_with_explicit_strikes_uses_real_quotes(chain):
    chain.puts = chain_frame("put", range(80, 121, 5), bids={95: 1.40, 90: 0.45}, asks={95: 1.50, 90: 0.55})
    chain.call_frame = chain_frame("call", range(80, 121, 5), bids={105: 1.30, 110: 0.35}, asks={105: 1.40, 110: 0.45})
    r = await run_market(long_put_strike=90, short_put_strike=95, short_call_strike=105, long_call_strike=110)
    assert r.calculation_status == "ok" and r.data_quality.data_basis == "market_quotes"
    prem = {leg.leg: (leg.premium, leg.premium_source) for leg in r.legs}
    assert prem == {"long_put": (0.55, "market_ask"), "short_put": (1.4, "market_bid"),
                    "short_call": (1.3, "market_bid"), "long_call": (0.45, "market_ask")}
    assert r.calculated_values.net_credit_per_share == pytest.approx(1.4 + 1.3 - 0.55 - 0.45)
    assert r.contract.expiration == EXP and r.contract.days_to_expiration == 30  # closest to 30 DTE
    assert r.data_quality.market_data_source.startswith("yfinance") and r.data_quality.retrieved_at
    assert "bid" in r.data_quality.pricing_convention and r.legs[0].open_interest == 100


@pytest.mark.asyncio
async def test_mid_pricing_uses_the_midpoint(chain):
    r = await run_market(long_put_strike=90, short_put_strike=95, short_call_strike=105,
                         long_call_strike=110, pricing="mid")
    assert all(leg.premium_source == "market_mid" for leg in r.legs)
    for leg in r.legs:
        assert leg.premium == pytest.approx((leg.bid + leg.ask) / 2, abs=1e-4)


@pytest.mark.asyncio
async def test_market_mode_selects_strikes_automatically(chain):
    r = await run_market(short_distance_pct=5.0, wing_width=5.0)
    strikes = {leg.leg: leg.strike for leg in r.legs}
    assert strikes == {"long_put": 90.0, "short_put": 95.0, "short_call": 105.0, "long_call": 110.0}
    assert any("selected automatically" in w for w in r.warnings)
    r2 = await run_market(short_distance_pct=9.0)  # default wing = the next listed strike
    s2 = {leg.leg: leg.strike for leg in r2.legs}
    assert s2 == {"long_put": 85.0, "short_put": 90.0, "short_call": 110.0, "long_call": 115.0}


@pytest.mark.asyncio
async def test_an_explicit_expiration_is_used_and_must_be_listed(chain):
    r = await run_market(expiration=EXP2, long_put_strike=90, short_put_strike=95,
                         short_call_strike=105, long_call_strike=110)
    assert r.contract.expiration == EXP2 and r.contract.days_to_expiration == 60
    bad = (TODAY + datetime.timedelta(days=45)).isoformat()
    r = await run_market(expiration=bad)
    assert r.calculation_status == "unavailable" and "not listed" in r.data_availability.message and EXP in r.data_availability.message


@pytest.mark.asyncio
async def test_missing_bid_and_ask_uses_last_price_and_marks_the_result_partial(chain):
    chain.puts = chain_frame("put", range(80, 121, 5), bids={95: 0.0}, asks={95: 0.0}, lasts={95: 1.25})
    r = await run_market(long_put_strike=90, short_put_strike=95, short_call_strike=105, long_call_strike=110)
    leg = next(x for x in r.legs if x.leg == "short_put")
    assert (leg.premium, leg.premium_source) == (1.25, "market_last") and "last traded" in leg.quote_note
    assert r.calculation_status == "partial" and any("short put" in w for w in r.warnings)
    assert r.calculated_values is not None


@pytest.mark.asyncio
async def test_a_leg_without_any_quote_makes_the_result_unavailable(chain):
    chain.call_frame = chain_frame("call", range(80, 121, 5), bids={105: 0.0}, asks={105: 0.0}, lasts={105: 0.0})
    r = await run_market(long_put_strike=90, short_put_strike=95, short_call_strike=105, long_call_strike=110)
    assert r.calculation_status == "unavailable" and r.calculated_values is None
    assert "short call 105" in r.data_availability.message
    assert next(x for x in r.legs if x.leg == "short_call").premium is None  # never made up


@pytest.mark.asyncio
async def test_a_strike_that_is_not_listed_is_reported(chain):
    r = await run_market(long_put_strike=90, short_put_strike=96, short_call_strike=105, long_call_strike=110)
    assert r.calculation_status == "unavailable" and "put strike 96 is not listed" in r.data_availability.message


@pytest.mark.asyncio
async def test_supplied_premiums_override_the_market_quote_and_are_labelled(chain):
    r = await run_market(long_put_strike=90, short_put_strike=95, short_call_strike=105,
                         long_call_strike=110, short_put_premium=1.75)
    assert r.data_quality.data_basis == "mixed"
    assert next(x for x in r.legs if x.leg == "short_put").premium_source == "user_supplied"
    assert next(x for x in r.legs if x.leg == "long_put").premium_source == "market_ask"


@pytest.mark.asyncio
async def test_symbol_without_listed_options(chain):
    chain.expirations = []
    r = await run_market()
    assert r.calculation_status == "unavailable" and "no listed options" in r.data_availability.message
    assert r.calculated_values is None and r.legs == []


@pytest.mark.asyncio
async def test_provider_failures_are_reported_not_treated_as_no_options(chain, monkeypatch):
    async def none(symbol):
        return None

    monkeypatch.setattr(ods.yfinance_client, "fetch_option_expirations", none)
    r = await run_market()
    assert r.calculation_status == "unavailable" and "did not respond" in r.data_availability.message
    monkeypatch.undo()


@pytest.mark.asyncio
async def test_chain_fetch_failure_and_empty_chain(chain):
    chain.fail_chain = True
    r = await run_market()
    assert r.calculation_status == "unavailable" and "could not be retrieved" in r.data_availability.message
    chain.fail_chain = False
    chain.puts = chain_frame("put", [])
    r = await run_market()
    assert r.calculation_status == "unavailable" and "no puts" in r.data_availability.message


@pytest.mark.asyncio
async def test_no_underlying_price_in_market_mode(chain):
    r = await run_market(spot=None)
    assert r.calculation_status == "unavailable" and "underlying price" in r.data_availability.message
    assert chain.calls == 0  # nothing was fetched


@pytest.mark.asyncio
async def test_auto_selection_without_strikes_far_enough_out(chain):
    r = await run_market(short_distance_pct=40.0)
    assert r.calculation_status == "unavailable" and "No listed strikes" in r.data_availability.message


def test_parse_chain_frame_skips_bad_rows_and_nans():
    df = pd.DataFrame([{"strike": 100, "bid": float("nan"), "ask": 1.0, "lastPrice": 0.9,
                        "volume": float("nan"), "openInterest": 5, "impliedVolatility": 0.25},
                       {"strike": float("nan"), "bid": 1, "ask": 1, "lastPrice": 1},
                       {"strike": -5, "bid": 1, "ask": 1, "lastPrice": 1}])
    out = ods.parse_chain_frame(df)
    assert list(out) == [100.0] and out[100.0].bid is None and out[100.0].volume is None
    assert out[100.0].implied_volatility_pct == 25.0
    assert ods.parse_chain_frame(None) == {} and ods.parse_chain_frame(pd.DataFrame()) == {}


# ---------------------------------------------------------------------------
# HTTP contract
# ---------------------------------------------------------------------------


class FakeCache:
    def __init__(self):
        self.store, self.sets = {}, []

    async def get_json(self, key):
        return self.store.get(key)

    async def set_json(self, key, value, ttl=None):
        self.store[key] = value
        self.sets.append((key, ttl))


@pytest.fixture
def client(monkeypatch, chain):
    cache = FakeCache()
    monkeypatch.setattr(strat_cache, "cache", cache)
    dates = pd.bdate_range(end=pd.Timestamp(TODAY), periods=30)
    rows = [types.SimpleNamespace(date=d.date(), close=100.0 + 0 * i, adjusted_close=100.0, volume=1)
            for i, d in enumerate(dates)]

    async def load_frame(db, symbol):
        from app.strategies.set_3_strategies.common import prices_to_frame
        return prices_to_frame(rows)

    async def no_db():
        yield None

    monkeypatch.setattr(data_service, "load_etf_price_frame", load_frame)
    app = FastAPI()
    register_exception_handlers(app)
    app.dependency_overrides[get_db] = no_db
    app.include_router(strategies_set3.router, prefix="/api")
    c = TestClient(app, raise_server_exceptions=False)
    c.cache = cache
    c.chain = chain
    return c


def test_endpoint_theoretical_mode_needs_no_options_data(client, monkeypatch):
    async def boom(symbol):
        raise AssertionError("option chain must not be fetched in theoretical mode")

    monkeypatch.setattr(ods.yfinance_client, "fetch_option_expirations", boom)
    r = client.get(URL + THEORY + "&ic_contracts=3")
    assert r.status_code == 200, r.text
    ApiResponse[QuantitativeSet3ExtendedResponse].model_validate(r.json())
    d = r.json()["data"]
    s = d["strategies"]["shortIronCondor"]
    assert s["strategyId"] == IC and s["category"] == "quantitative" and s["subcategory"] == "Options Strategies"
    cv = s["calculatedValues"]
    assert cv["netCredit"] == 600.0 and cv["maxProfit"] == 600.0 and cv["maxLoss"] == 900.0
    assert cv["lowerBreakeven"] == 93.0 and cv["upperBreakeven"] == 107.0
    assert cv["riskRewardRatio"] == 1.5 and cv["returnOnMaxRiskPct"] == pytest.approx(66.67, abs=0.01)
    assert s["dataQuality"]["dataBasis"] == "theoretical_user_inputs"
    assert len(s["payoffCurve"]) >= 41 and len(s["scenarios"]) == 7 and len(s["legs"]) == 4
    assert d["unavailable"] == {} and d["category"] == "quantitative"
    assert IC in [x["key"] for x in d["registeredStrategies"]]
    assert d["strategies"]["randomizedInvestmentSimulation"] is None  # only the selected strategy ran
    assert client.cache.sets == []  # theoretical results are not cached


def test_endpoint_market_mode_uses_the_stored_close_and_caches_briefly(client):
    r = client.get(URL + "&ic_short_distance_pct=5&ic_wing_width=5")
    assert r.status_code == 200, r.text
    s = r.json()["data"]["strategies"]["shortIronCondor"]
    assert s["calculationStatus"] in ("ok", "partial") and s["contract"]["underlyingPrice"] == 100.0
    assert s["contract"]["underlyingPriceSource"] == "latest stored adjusted close"
    assert s["dataQuality"]["dataBasis"] == "market_quotes" and s["contract"]["expiration"] == EXP
    assert len(client.cache.sets) == 1 and client.cache.sets[0][1] == 300
    calls_before = client.chain.calls
    again = client.get(URL + "&ic_short_distance_pct=5&ic_wing_width=5")
    assert again.json()["data"]["strategies"]["shortIronCondor"] == s
    assert client.chain.calls == calls_before  # served from cache


def test_endpoint_reports_unavailable_options_in_the_envelope(client):
    client.chain.expirations = []
    r = client.get(URL)
    d = r.json()["data"]
    assert r.status_code == 200 and d["strategies"]["shortIronCondor"]["calculatedValues"] is None
    assert "no listed options" in d["unavailable"][IC] and "no listed options" in r.json()["message"]
    assert client.cache.sets == []  # failures are never cached


@pytest.mark.parametrize("query", [
    "&ic_long_put_strike=95&ic_short_put_strike=90&ic_short_call_strike=105&ic_long_call_strike=110",
    "&ic_long_put_strike=90&ic_short_put_strike=95",
    "&ic_contracts=0", "&ic_multiplier=0", "&ic_expiration=tomorrow", "&ic_pricing=last",
    "&ic_long_put_premium=-1",
])
def test_endpoint_rejects_invalid_inputs_with_the_422_envelope(client, query):
    r = client.get(URL + query)
    assert r.status_code == 422 and r.json()["success"] is False and r.json()["data"] is None


def test_default_quantitative_call_does_not_run_the_options_strategy(client):
    r = client.get("/api/etfs/VOO/strategies/quantitative_set3?strategies=asymmetric_volatility_persistence&avp_garch_enabled=false")
    assert r.status_code == 200 and r.json()["data"]["strategies"]["shortIronCondor"] is None
    assert client.chain.calls == 0
    assert strategies_set3._select(None) == [
        k for k in strategies_set3.QUANTITATIVE_SET3_STRATEGY_KEYS if k not in strategies_set3.OPT_IN_STRATEGY_KEYS]
    assert strategies_set3._select(IC) == [IC]


def test_endpoint_is_get_only_and_adds_no_post_route(client):
    assert client.post(URL, json={}).status_code == 405
