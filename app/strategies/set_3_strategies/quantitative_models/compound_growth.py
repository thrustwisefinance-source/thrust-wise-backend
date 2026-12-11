"""
Compound Growth Calculator (Quantitative -> Financial Projection).

A projection utility, NOT a trading strategy: it needs no symbol, no price data and
no database. Pure functions, unit-testable in isolation.

Model
-----
* ``annual_return`` is a NOMINAL annual rate in percent, compounded ``m`` times a year
  (annual 1, semi-annual 2, quarterly 4, monthly 12, daily 365); each compounding step
  multiplies the balance by ``1 + r/m``.
* ``annual_contribution`` is the TOTAL added per year, split evenly over ``c`` payments
  (annual 1, semi-annual 2, quarterly 4, monthly 12). ``contribution_timing`` "end"
  (default) pays at the end of each period (ordinary annuity), "start" at the start of
  each period (annuity due). At an instant where compounding and a payment coincide,
  interest is credited first, then the payment is added.
* The simulation walks the exact event instants (compounding and payment dates), so any
  combination of compounding and contribution frequency is handled. Between two events the
  balance grows by ``(1 + r/m) ** (m * elapsed_years)``: on compounding dates that is exactly
  one period of interest, and a payment made between two compounding dates earns interest only
  for the time it was invested (equivalent to using the effective rate per payment period).
* ``years_required`` is the time of the FIRST event instant at which the balance reaches
  the target, assuming the same contribution schedule continues past ``years`` (searched
  up to ``MAX_PROJECTION_YEARS``). It therefore has the resolution of the event schedule.
* Zero initial investment and zero contributions are valid inputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.strategies.set_3_strategies.schemas.quantitative import (
    COMPOUND_GROWTH_ID,
    COMPOUNDING_PER_YEAR,
    CONTRIBUTIONS_PER_YEAR,
    MAX_PROJECTION_YEARS,
    CompoundGrowthParams,
    CompoundGrowthResult,
    CompoundGrowthSummary,
    ScenarioResult,
    TargetAnalysis,
    YearlyBalance,
)

CALCULATION_VERSION = "cgc-1.0.0"
_EPS = 1e-9


@dataclass(frozen=True)
class SimulationOutcome:
    rows: list[dict]
    final_value: float
    total_contributions: float  # initial + additional, over the requested duration
    additional_contributions: float
    years_to_target: float | None
    balance_at_duration: float


def _money(x: float) -> float:
    return round(x, 2)


def simulate(
    *,
    initial: float,
    annual_return_pct: float,
    annual_contribution: float,
    years: int,
    compounding_per_year: int,
    contributions_per_year: int,
    timing: str,
    target: float | None,
    max_years: int = MAX_PROJECTION_YEARS,
) -> SimulationOutcome:
    """Exact event-by-event projection (see module docstring)."""
    m, c = compounding_per_year, contributions_per_year
    grid = m * c // math.gcd(m, c)  # events lie on a grid of 1/grid of a year
    step_m, step_c = grid // m, grid // c
    period_rate = annual_return_pct / 100.0 / m
    payment = annual_contribution / c
    t_duration = grid * years
    t_total = grid * (max_years if target is not None else years)

    balance = float(initial)
    additional_total = 0.0  # contributions made within the requested duration
    year_start, year_contrib = balance, 0.0
    rows: list[dict] = []
    years_to_target: float | None = None
    balance_at_duration = float(initial)
    final_value = float(initial)

    # A target that cannot be approached: balance never grows and nothing is added.
    hopeless = target is not None and annual_contribution == 0 and annual_return_pct <= 0
    if target is not None and initial >= target - _EPS:
        years_to_target = 0.0
    if hopeless:
        t_total = t_duration

    t_m = step_m
    t_prev = 0
    t_c = 0 if timing == "start" else step_c

    def close_year(t: int) -> None:
        nonlocal year_start, year_contrib
        growth = balance - year_start - year_contrib
        rows.append({
            "year": t // grid, "start": year_start, "contrib": year_contrib, "growth": growth,
            "end": balance, "cum_contrib": initial + additional_total,
        })
        year_start, year_contrib = balance, 0.0

    while True:
        t = min(t_m, t_c)
        if t > t_total:
            break
        if t > t_prev:
            # Growth between two events: (1 + r/m) ** (compounding periods elapsed). On a
            # compounding date this is exactly one period's interest; for a payment that falls
            # between compounding dates interest accrues pro rata, so a deposit never earns
            # interest for time it was not invested.
            balance *= (1.0 + period_rate) ** (m * (t - t_prev) / grid)
            t_prev = t
        if t == t_m:
            t_m += step_m
        year_end = t > 0 and t % grid == 0
        in_duration = t <= t_duration

        if timing == "start" and year_end and in_duration:
            close_year(t)
        if t == t_c:
            # Contributions are part of the requested duration only while t < t_duration (start)
            # or t <= t_duration (end); beyond it they only feed the target search.
            counts = (t < t_duration) if timing == "start" else (t <= t_duration)
            balance += payment
            if counts:
                additional_total += payment
                year_contrib += payment
            t_c += step_c
        if timing == "end" and year_end and in_duration:
            close_year(t)

        if t == t_duration:
            balance_at_duration = rows[-1]["end"] if rows else balance
            final_value = balance_at_duration
        if target is not None and years_to_target is None and balance >= target - _EPS * max(1.0, target):
            years_to_target = t / grid
        if t >= t_duration and (target is None or years_to_target is not None or hopeless):
            break

    return SimulationOutcome(
        rows=rows,
        final_value=final_value,
        total_contributions=initial + additional_total,
        additional_contributions=additional_total,
        years_to_target=years_to_target,
        balance_at_duration=balance_at_duration,
    )


def effective_annual_return_pct(annual_return_pct: float, compounding_per_year: int) -> float:
    return ((1.0 + annual_return_pct / 100.0 / compounding_per_year) ** compounding_per_year - 1.0) * 100.0


def _target_analysis(p: CompoundGrowthParams, sim: SimulationOutcome) -> TargetAnalysis:
    end = _money(sim.balance_at_duration)
    if p.target_amount is None:
        return TargetAnalysis(status="no_target", balance_at_end_of_duration=end,
                              message="No target amount was supplied.")
    t = p.target_amount
    shortfall = _money(max(0.0, t - sim.balance_at_duration))
    yrs = sim.years_to_target
    if p.initial_investment >= t - _EPS:
        return TargetAnalysis(
            target_amount=t, status="already_reached", years_required=0.0, reached_within_duration=True,
            balance_at_end_of_duration=end, shortfall_at_end_of_duration=0.0,
            message="The initial investment already meets or exceeds the target.")
    if yrs is not None and yrs <= p.years + _EPS:
        return TargetAnalysis(
            target_amount=t, status="reached", years_required=round(yrs, 4), reached_within_duration=True,
            balance_at_end_of_duration=end, shortfall_at_end_of_duration=0.0,
            message=f"The target is reached after about {yrs:.2f} years, within the {p.years}-year duration.")
    if yrs is not None:
        return TargetAnalysis(
            target_amount=t, status="reached_after_duration", years_required=round(yrs, 4),
            reached_within_duration=False, balance_at_end_of_duration=end,
            shortfall_at_end_of_duration=shortfall,
            message=(f"The target is not reached within {p.years} years (short by {shortfall:,.2f}); "
                     f"it would be reached after about {yrs:.2f} years if the same contributions continued."))
    return TargetAnalysis(
        target_amount=t, status="not_reachable", years_required=None, reached_within_duration=False,
        balance_at_end_of_duration=end, shortfall_at_end_of_duration=shortfall,
        message=(f"The target cannot be reached within {MAX_PROJECTION_YEARS} years with these inputs "
                 "(the return and contributions are too low, or the return is not positive)."))


def calculate(params: CompoundGrowthParams) -> CompoundGrowthResult:
    """Run the projection (and any comparison scenarios) for validated parameters."""
    m = COMPOUNDING_PER_YEAR[params.compounding_frequency]
    c = CONTRIBUTIONS_PER_YEAR[params.contribution_frequency]

    def run(rate: float) -> SimulationOutcome:
        return simulate(
            initial=params.initial_investment, annual_return_pct=rate,
            annual_contribution=params.annual_contribution, years=params.years,
            compounding_per_year=m, contributions_per_year=c, timing=params.contribution_timing,
            target=params.target_amount,
        )

    sim = run(params.annual_return)
    final = sim.final_value
    total_contrib = sim.total_contributions
    growth = final - total_contrib

    yearly = [
        YearlyBalance(
            year=r["year"], start_balance=_money(r["start"]), contributions=_money(r["contrib"]),
            growth=_money(r["growth"]), end_balance=_money(r["end"]),
            cumulative_contributions=_money(r["cum_contrib"]),
            cumulative_growth=_money(r["end"] - r["cum_contrib"]),
            growth_share_pct=round((r["end"] - r["cum_contrib"]) / r["end"] * 100, 2) if r["end"] > 0 else None,
        )
        for r in sim.rows
    ]

    summary = CompoundGrowthSummary(
        initial_investment=_money(params.initial_investment),
        additional_contributions=_money(sim.additional_contributions),
        total_contributions=_money(total_contrib),
        final_value=_money(final),
        total_growth=_money(growth),
        growth_share_pct=round(growth / final * 100, 2) if final > 0 else None,
        growth_to_contribution_ratio=round(growth / total_contrib, 4) if total_contrib > 0 else None,
        effective_annual_return_pct=round(effective_annual_return_pct(params.annual_return, m), 4),
    )
    target = _target_analysis(params, sim)

    scenarios: list[ScenarioResult] = []
    if params.compare_returns:
        rates = list(dict.fromkeys([params.annual_return, *params.compare_returns]))
        for rate in rates:
            s = sim if rate == params.annual_return else run(rate)
            analysis = _target_analysis(params, s)
            scenarios.append(ScenarioResult(
                annual_return_pct=rate, final_value=_money(s.final_value),
                total_contributions=_money(s.total_contributions),
                total_growth=_money(s.final_value - s.total_contributions),
                years_required_for_target=analysis.years_required, target_status=analysis.status,
            ))

    warnings: list[str] = []
    if params.initial_investment == 0 and params.annual_contribution == 0:
        warnings.append("Nothing is invested (zero initial investment and zero contributions), so the balance stays 0.")
    elif params.initial_investment == 0:
        warnings.append("The initial investment is zero: growth comes only from the contributions.")
    if params.annual_return <= 0 and params.annual_contribution > 0:
        warnings.append("The expected return is not positive, so growth is zero or negative.")
    if params.annual_contribution > 0 and params.compounding_frequency == "daily" and params.contribution_frequency == "annual":
        warnings.append("Daily compounding with one annual payment: the payment only earns interest after it is made.")

    return CompoundGrowthResult(
        calculation_version=CALCULATION_VERSION,
        parameters=params,
        summary=summary,
        target=target,
        yearly_balances=yearly,
        scenarios=scenarios,
        warnings=warnings,
        assumptions=[
            "The return is a constant nominal annual rate compounded at the chosen frequency; real "
            "returns vary from year to year and are not guaranteed.",
            "annualContribution is the total per year, split evenly over the contribution frequency; "
            f"payments are made at the {'end' if params.contribution_timing == 'end' else 'start'} of each period.",
            "Fees, taxes and inflation are not modelled.",
            "yearsRequired is the first compounding/contribution date at which the balance reaches the "
            "target, assuming the same contributions continue beyond the chosen duration.",
        ],
    )


__all__ = ["calculate", "simulate", "COMPOUND_GROWTH_ID", "CALCULATION_VERSION"]
