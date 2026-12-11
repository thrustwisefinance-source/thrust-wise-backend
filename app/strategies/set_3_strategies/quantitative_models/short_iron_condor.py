"""
Short Iron Condor (Quantitative -> Options Strategies, internal subtype ``options_based``).

Four legs, same expiration:
    buy  the lower-strike put   (long put)      K1
    sell the higher-strike put  (short put)     K2
    sell the lower-strike call  (short call)    K3
    buy  the higher-strike call (long call)     K4       K1 < K2 < K3 < K4

Per share, at expiration, with net credit ``C = sp + sc - lp - lc`` (premiums per share):

    P/L(S)      = C + max(K1-S,0) - max(K2-S,0) - max(S-K3,0) + max(S-K4,0)
    max profit  = C                          (K2 <= S <= K3)
    max loss    = max(K2-K1, K4-K3) - C      (only one wing can finish in the money)
    lower B/E   = K2 - C       upper B/E = K3 + C
    risk/reward = max loss / max profit      return on max risk = max profit / max loss

Every money figure is multiplied by ``contracts * multiplier``. Options are treated as
European/held to expiration: early assignment, commissions, margin and taxes are NOT modelled.

Premiums are either supplied by the caller (THEORETICAL) or read from a real option-chain
quote; they are never estimated. A missing bid/ask falls back to the last traded price with a
warning, and to "unavailable" when there is no price at all.
"""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass

from app.strategies.set_3_strategies.base import CATEGORY_QUANTITATIVE, StrategyDescriptor
from app.strategies.set_3_strategies.schemas.quantitative import (
    SHORT_IRON_CONDOR_ID,
    DataAvailability,
    Interpretation,
    IronCondorCalculatedValues,
    IronCondorContract,
    IronCondorDataQuality,
    IronCondorLeg,
    IronCondorPayoffPoint,
    IronCondorScenario,
    ShortIronCondorParams,
    ShortIronCondorResult,
)
from app.strategies.set_3_strategies.services import option_data_service as ods
from app.strategies.set_3_strategies.services.option_data_service import (
    ChainSnapshot,
    OptionQuote,
    OptionsUnavailable,
)

CALCULATION_VERSION = "ic-1.0.0"
OPTIONS_SUBCATEGORY = "Options Strategies"
INTERNAL_SUBTYPE = "options_based"
DESCRIPTOR = StrategyDescriptor(
    strategy_id=SHORT_IRON_CONDOR_ID,
    name="Short Iron Condor",
    category=CATEGORY_QUANTITATIVE,
    subcategory=OPTIONS_SUBCATEGORY,
    description=(
        "A defined-risk, range-bound options strategy: buy a lower put, sell a higher put, "
        "sell a lower call and buy a higher call, all with the same expiration. It earns a net "
        "credit and keeps it if the underlying finishes between the two short strikes; the loss "
        "is capped by the wider wing. Payoff figures are at expiration and exclude commissions, "
        "early assignment and margin."
    ),
    calculation_version=CALCULATION_VERSION,
)
THEORETICAL_NOTE = (
    "Payoff figures are theoretical calculations at expiration from the strikes and premiums "
    "shown; they are not a prediction, a recommendation, or a guaranteed executable price. "
    "Commissions, early assignment, margin and taxes are not modelled."
)
LEG_ORDER = ("long_put", "short_put", "short_call", "long_call")
_LEG_SPEC = {
    "long_put": ("buy", "put"),
    "short_put": ("sell", "put"),
    "short_call": ("sell", "call"),
    "long_call": ("buy", "call"),
}


def _r(x: float, nd: int = 2) -> float:
    return round(float(x) + 0.0, nd)


# ---------------------------------------------------------------------------
# Pure payoff maths
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Condor:
    long_put: float
    short_put: float
    short_call: float
    long_call: float
    net_credit: float  # per share

    @property
    def put_wing(self) -> float:
        return self.short_put - self.long_put

    @property
    def call_wing(self) -> float:
        return self.long_call - self.short_call


def validate_strikes(lp: float, sp: float, sc: float, lc: float) -> None:
    if not (lp < sp < sc < lc):
        raise ValueError(
            "invalid strike ordering: require long put < short put < short call < long call"
        )


def net_credit(lp_prem: float, sp_prem: float, sc_prem: float, lc_prem: float) -> float:
    """Sell short put + short call, buy long put + long call (premiums per share)."""
    return sp_prem + sc_prem - lp_prem - lc_prem


def pnl_per_share(c: Condor, s: float) -> float:
    return (
        c.net_credit
        + max(c.long_put - s, 0.0)
        - max(c.short_put - s, 0.0)
        - max(s - c.short_call, 0.0)
        + max(s - c.long_call, 0.0)
    )


def max_loss_per_share(c: Condor) -> float:
    return max(c.put_wing, c.call_wing) - c.net_credit


def breakevens(c: Condor) -> tuple[float, float]:
    return c.short_put - c.net_credit, c.short_call + c.net_credit


def payoff_grid(c: Condor, points: int) -> list[float]:
    low = max(0.0, c.long_put - max(c.put_wing, c.long_put * 0.05))
    high = c.long_call + max(c.call_wing, c.long_call * 0.05)
    step = (high - low) / (points - 1)
    grid = {round(low + i * step, 4) for i in range(points)}
    lo_be, up_be = breakevens(c)
    for key in (c.long_put, c.short_put, c.short_call, c.long_call, lo_be, up_be):
        if low <= key <= high:
            grid.add(round(key, 4))
    return sorted(grid)


# ---------------------------------------------------------------------------
# Quotes -> premium (never fabricated)
# ---------------------------------------------------------------------------


def _good(x: float | None) -> bool:
    return x is not None and math.isfinite(x) and x > 0


def premium_from_quote(
    quote: OptionQuote, action: str, pricing: str
) -> tuple[float | None, str, str | None]:
    """(premium per share, source label, note). ``None`` premium = no usable price."""
    bid, ask, last = quote.bid, quote.ask, quote.last_price
    crossed = _good(bid) and _good(ask) and ask < bid  # type: ignore[operator]
    if pricing == "mid" and _good(bid) and _good(ask) and not crossed:
        return _r((bid + ask) / 2, 4), "market_mid", None  # type: ignore[operator]
    if pricing == "natural":
        side = bid if action == "sell" else ask
        if _good(side) and not crossed:
            return _r(side, 4), "market_bid" if action == "sell" else "market_ask", None  # type: ignore[arg-type]
    if _good(last):
        why = "crossed bid/ask" if crossed else "missing bid/ask" if not (_good(bid) or _good(ask)) else (
            "incomplete bid/ask"
        )
        return _r(last, 4), "market_last", f"{why}; last traded price used (may be stale)"  # type: ignore[arg-type]
    return None, "unavailable", "no bid, ask or last traded price available"


def _leg(name: str, strike: float, premium: float | None, source: str,
         quote: OptionQuote | None = None, note: str | None = None) -> IronCondorLeg:
    action, option_type = _LEG_SPEC[name]
    return IronCondorLeg(
        leg=name,  # type: ignore[arg-type]
        action=action,  # type: ignore[arg-type]
        option_type=option_type,  # type: ignore[arg-type]
        strike=_r(strike, 4),
        premium=None if premium is None else _r(premium, 4),
        premium_source=source,
        bid=quote.bid if quote else None,
        ask=quote.ask if quote else None,
        last_price=quote.last_price if quote else None,
        volume=quote.volume if quote else None,
        open_interest=quote.open_interest if quote else None,
        implied_volatility_pct=quote.implied_volatility_pct if quote else None,
        quote_note=note,
    )


# ---------------------------------------------------------------------------
# Strike selection from a real chain
# ---------------------------------------------------------------------------


def select_strikes(
    spot: float, snap: ChainSnapshot, distance_pct: float, wing_width: float | None
) -> tuple[float, float, float, float]:
    """Short strikes: the listed put at/below spot*(1-d) and call at/above spot*(1+d).
    Long strikes: ``wing_width`` further out (nearest listed strike at/beyond it), or the next
    listed strike when no width is given. Raises ``OptionsUnavailable`` when the chain cannot
    provide all four."""
    puts = sorted(snap.puts)
    calls = sorted(snap.calls)
    sp = max((k for k in puts if k <= spot * (1 - distance_pct / 100)), default=None)
    sc = min((k for k in calls if k >= spot * (1 + distance_pct / 100)), default=None)
    if sp is None or sc is None:
        raise OptionsUnavailable(
            f"No listed strikes at least {distance_pct:g}% away from the underlying price "
            f"({spot:g}) for expiration {snap.expiration}; supply the strikes explicitly."
        )
    if wing_width is None:
        lp = max((k for k in puts if k < sp), default=None)
        lc = min((k for k in calls if k > sc), default=None)
    else:
        lp = max((k for k in puts if k <= sp - wing_width + 1e-9), default=None)
        lc = min((k for k in calls if k >= sc + wing_width - 1e-9), default=None)
    if lp is None or lc is None:
        raise OptionsUnavailable(
            f"The option chain for expiration {snap.expiration} has no listed strikes for the "
            "protective wings; supply the strikes explicitly or reduce the wing width."
        )
    return lp, sp, sc, lc


# ---------------------------------------------------------------------------
# Result assembly
# ---------------------------------------------------------------------------


def _envelope(symbol: str, params: ShortIronCondorParams, availability: DataAvailability,
              status: str, **extra) -> ShortIronCondorResult:
    return ShortIronCondorResult(
        strategy_id=DESCRIPTOR.strategy_id,
        strategy_name=DESCRIPTOR.name,
        subcategory=DESCRIPTOR.subcategory,
        symbol=symbol,
        description=DESCRIPTOR.description,
        calculation_version=CALCULATION_VERSION,
        parameters=params,
        data_availability=availability,
        calculation_status=status,  # type: ignore[arg-type]
        notes=[f"Internal subtype: {INTERNAL_SUBTYPE}.", THEORETICAL_NOTE],
        **extra,
    )


def unavailable_result(
    symbol: str, params: ShortIronCondorParams, message: str, *, status: str = "unavailable",
    error: str | None = None, legs: list[IronCondorLeg] | None = None,
    contract: IronCondorContract | None = None,
) -> ShortIronCondorResult:
    return _envelope(
        symbol, params, DataAvailability(status="unavailable", message=message), status,
        error=error if error is not None else (message if status == "error" else None),
        legs=legs or [], contract=contract,
    )


def build_result(
    symbol: str,
    params: ShortIronCondorParams,
    condor: Condor,
    legs: list[IronCondorLeg],
    contract: IronCondorContract,
    data_basis: str,
    pricing_convention: str,
    warnings: list[str],
    market_source: str | None = None,
    retrieved_at: str | None = None,
) -> ShortIronCondorResult:
    mult = params.contracts * params.multiplier
    credit = condor.net_credit
    max_loss_ps = max_loss_per_share(condor)
    lo_be, up_be = breakevens(condor)
    spot = contract.underlying_price
    warnings = list(warnings)

    if credit <= 0:
        warnings.append(
            "The four premiums produce a net DEBIT, not a credit: this is not a short iron "
            "condor in practice and the position loses money everywhere."
        )
    if max_loss_ps <= 0:
        warnings.append(
            "The net credit is at least as large as the widest wing, which would be a riskless "
            "profit. Real markets do not offer this: the premiums are probably stale or wrong."
        )
    if condor.put_wing != condor.call_wing:
        warnings.append(
            f"The wings are unequal (put {condor.put_wing:g}, call {condor.call_wing:g}); "
            "the maximum loss uses the wider wing."
        )
    if spot is not None and not (condor.short_put < spot < condor.short_call):
        warnings.append(
            "The underlying price is outside the short strikes, so the position starts "
            "with a loss risk on one side."
        )

    max_profit = credit * mult
    max_loss = max_loss_ps * mult
    rr = (max_loss / max_profit) if max_profit > 0 and max_loss > 0 else None
    values = IronCondorCalculatedValues(
        net_credit_per_share=_r(credit, 4),
        net_credit=_r(credit * mult),
        is_net_credit=credit > 0,
        max_profit=_r(max_profit),
        max_loss=_r(max_loss),
        lower_breakeven=_r(lo_be, 4),
        upper_breakeven=_r(up_be, 4),
        breakeven_range_width=_r(up_be - lo_be, 4),
        put_wing_width=_r(condor.put_wing, 4),
        call_wing_width=_r(condor.call_wing, 4),
        risk_reward_ratio=_r(rr, 4) if rr is not None else None,
        reward_risk_ratio=_r(1 / rr, 4) if rr else None,
        return_on_max_risk_pct=_r(max_profit / max_loss * 100, 2) if max_loss > 0 else None,
        max_profit_range=[_r(condor.short_put, 4), _r(condor.short_call, 4)],
        lower_breakeven_distance_pct=_r((lo_be / spot - 1) * 100, 2) if spot else None,
        upper_breakeven_distance_pct=_r((up_be / spot - 1) * 100, 2) if spot else None,
        profit_loss_at_current_price=_r(pnl_per_share(condor, spot) * mult) if spot else None,
        contracts=params.contracts,
        multiplier=params.multiplier,
        capital_at_risk=_r(max(max_loss, 0.0)),
    )
    curve = [
        IronCondorPayoffPoint(
            underlying_price=s,
            profit_loss=_r(pnl_per_share(condor, s) * mult),
            profit_loss_per_share=_r(pnl_per_share(condor, s), 4),
            return_on_max_risk_pct=(
                _r(pnl_per_share(condor, s) * mult / max_loss * 100, 2) if max_loss > 0 else None
            ),
        )
        for s in payoff_grid(condor, params.payoff_points)
    ]
    mid = (condor.short_put + condor.short_call) / 2
    scenarios = [
        IronCondorScenario(label=lbl, underlying_price=_r(px, 4), profit_loss=_r(pnl_per_share(condor, px) * mult))
        for lbl, px in (
            ("At or below the long put strike", condor.long_put),
            ("At the short put strike", condor.short_put),
            ("At the lower breakeven", lo_be),
            ("Midpoint of the short strikes", mid),
            ("At the upper breakeven", up_be),
            ("At the short call strike", condor.short_call),
            ("At or above the long call strike", condor.long_call),
        )
    ]
    summary = (
        f"Net {'credit' if credit > 0 else 'debit'} of {abs(values.net_credit):,.2f}; maximum profit "
        f"{values.max_profit:,.2f} if the underlying finishes between {condor.short_put:g} and "
        f"{condor.short_call:g}, maximum loss {values.max_loss:,.2f}, breakevens "
        f"{values.lower_breakeven:g} and {values.upper_breakeven:g}."
    )
    status = "partial" if any(w.startswith("Stale") or "last traded" in w for w in warnings) else "ok"
    result = _envelope(
        symbol, params, DataAvailability(status="available" if status == "ok" else "partial",
                                         components={l.leg: l.premium_source for l in legs}),
        status,
        contract=contract,
        legs=legs,
        calculated_values=values,
        payoff_curve=curve,
        scenarios=scenarios,
        data_quality=IronCondorDataQuality(
            data_basis=data_basis,  # type: ignore[arg-type]
            pricing_convention=pricing_convention,
            market_data_source=market_source,
            retrieved_at=retrieved_at,
            theoretical_note=THEORETICAL_NOTE,
        ),
        interpretation=Interpretation(summary=summary, classification="defined_risk_credit_spread_pair"),
        warnings=warnings,
    )
    return result


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

THEORETICAL_CONVENTION = "All four premiums were supplied by the caller (per share)."


def _contract(params: ShortIronCondorParams, expiration: str | None, spot: float | None,
              spot_source: str | None, spot_as_of: str | None, today: datetime.date) -> IronCondorContract:
    dte = (datetime.date.fromisoformat(expiration) - today).days if expiration else None
    return IronCondorContract(
        expiration=expiration, days_to_expiration=dte, underlying_price=spot,
        underlying_price_source=spot_source, underlying_price_as_of=spot_as_of,
        contracts=params.contracts, multiplier=params.multiplier,
    )


def _supplied_premiums(p: ShortIronCondorParams) -> dict[str, float | None]:
    return {
        "long_put": p.long_put_premium, "short_put": p.short_put_premium,
        "short_call": p.short_call_premium, "long_call": p.long_call_premium,
    }


async def run_short_iron_condor(
    symbol: str,
    params: ShortIronCondorParams,
    *,
    spot: float | None,
    spot_source: str | None,
    spot_as_of: str | None,
    today: datetime.date,
) -> ShortIronCondorResult:
    """Theoretical when all strikes and premiums are supplied, otherwise market-quote based."""
    if params.underlying_price is not None:
        spot, spot_source, spot_as_of = params.underlying_price, "user_supplied", None
    supplied = _supplied_premiums(params)
    strikes_given = params.long_put_strike is not None
    theoretical = strikes_given and all(v is not None for v in supplied.values())

    if params.expiration is not None and datetime.date.fromisoformat(params.expiration) < today:
        return unavailable_result(
            symbol, params, f"Expiration {params.expiration} is in the past.",
            contract=_contract(params, params.expiration, spot, spot_source, spot_as_of, today),
        )

    if theoretical:
        lp, sp, sc, lc = (params.long_put_strike, params.short_put_strike,
                          params.short_call_strike, params.long_call_strike)
        strikes = dict(zip(LEG_ORDER, (lp, sp, sc, lc)))
        legs = [_leg(n, strikes[n], supplied[n], "user_supplied") for n in LEG_ORDER]  # type: ignore[arg-type]
        condor = Condor(lp, sp, sc, lc, net_credit(*(supplied[n] for n in LEG_ORDER)))  # type: ignore[arg-type]
        contract = _contract(params, params.expiration, spot, spot_source, spot_as_of, today)
        return build_result(symbol, params, condor, legs, contract, "theoretical_user_inputs",
                            THEORETICAL_CONVENTION, [])

    # ---- market-quote mode ----
    if spot is None:
        return unavailable_result(
            symbol, params,
            "No underlying price is available: supply ic_underlying_price or wait until price "
            "data for this symbol has been ingested.",
        )
    try:
        snap = await ods.load_chain(symbol, params.expiration, params.target_dte, today)
    except OptionsUnavailable as exc:
        return unavailable_result(
            symbol, params, str(exc),
            contract=_contract(params, params.expiration, spot, spot_source, spot_as_of, today),
        )
    contract = _contract(params, snap.expiration, spot, spot_source, spot_as_of, today)
    warnings: list[str] = []
    try:
        if strikes_given:
            lp, sp, sc, lc = (params.long_put_strike, params.short_put_strike,
                              params.short_call_strike, params.long_call_strike)
        else:
            lp, sp, sc, lc = select_strikes(spot, snap, params.short_distance_pct, params.wing_width)
            warnings.append(
                "Strikes were selected automatically from the option chain "
                f"(short strikes about {params.short_distance_pct:g}% from the underlying)."
            )
        strikes = dict(zip(LEG_ORDER, (lp, sp, sc, lc)))
        validate_strikes(lp, sp, sc, lc)  # type: ignore[arg-type]
    except OptionsUnavailable as exc:
        return unavailable_result(symbol, params, str(exc), contract=contract)
    except ValueError as exc:
        return unavailable_result(symbol, params, str(exc), contract=contract)

    legs: list[IronCondorLeg] = []
    premiums: dict[str, float] = {}
    problems: list[str] = []
    for name in LEG_ORDER:
        action, option_type = _LEG_SPEC[name]
        book = snap.puts if option_type == "put" else snap.calls
        strike = round(strikes[name], 4)  # type: ignore[arg-type]
        quote = book.get(strike)
        if supplied[name] is not None:
            legs.append(_leg(name, strike, supplied[name], "user_supplied", quote))
            premiums[name] = supplied[name]  # type: ignore[assignment]
            continue
        if quote is None:
            problems.append(f"{option_type} strike {strike:g} is not listed for {snap.expiration}")
            legs.append(_leg(name, strike, None, "unavailable", None, "strike not listed"))
            continue
        prem, source, note = premium_from_quote(quote, action, params.pricing)
        legs.append(_leg(name, strike, prem, source, quote, note))
        if prem is None:
            problems.append(f"{name.replace('_', ' ')} {strike:g}: {note}")
        else:
            premiums[name] = prem
            if note:
                warnings.append(f"Stale-quote risk - {name.replace('_', ' ')} {strike:g}: {note}.")
    if problems:
        return unavailable_result(
            symbol, params,
            "Cannot price the iron condor from real quotes: " + "; ".join(problems) + ".",
            legs=legs, contract=contract,
        )

    any_supplied = any(v is not None for v in supplied.values())
    convention = (
        "Short legs at the bid, long legs at the ask (conservative natural fill)."
        if params.pricing == "natural"
        else "Every leg at the bid/ask midpoint (optimistic; may not be executable)."
    )
    condor = Condor(lp, sp, sc, lc, net_credit(*(premiums[n] for n in LEG_ORDER)))  # type: ignore[arg-type]
    return build_result(
        symbol, params, condor, legs, contract,
        "mixed" if any_supplied else "market_quotes", convention, warnings,
        market_source=ods.MARKET_DATA_SOURCE, retrieved_at=snap.retrieved_at,
    )
