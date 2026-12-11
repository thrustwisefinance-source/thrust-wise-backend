"""
Stock Scanner -> Quantitative Screening: Dividend Stock Screener.

Screens the existing S&P 500 universe on dividend yield, annual dividend, payout
ratio, dividend growth, historical consistency, payment frequency, sustainability
and cut risk. Stocks are NOT ranked on yield alone: the overall score (0-100)
weighs yield together with payout safety, growth, consistency, earnings coverage
and cut risk, and an unusually high yield is scored DOWN (a likely yield trap).

All functions here are pure (no I/O) except ``scan_universe``, which only
orchestrates them. Data comes from ``services/dividend_data_service``.

SCORING METHODOLOGY (version ``divscreen-1.0.0``; weights add up to 100)

  Yield attractiveness  20   0 % -> 0; linear up to 4 % -> 20; 4-6 % -> 20;
                             6-8 % -> 12; above 8 % -> 6 (yield-trap caution)
  Payout safety         20   payout <=40 % 20 | <=60 % 16 | <=75 % 12 | <=90 % 6 |
                             <=100 % 2 | >100 % or negative earnings 0
  Dividend growth       15   CAGR >=10 % 15 | >=5 % 12 | >=2 % 8 | >=0 % 5 | <0 % 0
  Consistency           20   20 x (years without a cut / years of history available,
                             at most 10); needs >= 2 complete years
  Earnings coverage     15   trailing EPS / annual dividend: >=2 15 | >=1.5 12 |
                             >=1.2 8 | >=1.0 4 | <1.0 or EPS <= 0 -> 0
  Cut-risk              10   low 10 | moderate 5 | high 0

A component whose input is unavailable is NOT scored as 0: the overall score is
normalised over the components that could be evaluated, and ``coverage_pct`` /
``reliability`` say how much of the 100 points had data. Non-payers have no
score. Special (one-off) dividends are detected (more than 3x the median payment)
and excluded from annual totals, growth and cut detection.

Sustainability and cut risk have their own point systems documented in
``assess_sustainability`` / ``assess_cut_risk``. This is a screening analytic -
never a buy / sell / hold recommendation or a guarantee that a dividend will be paid.
"""

from __future__ import annotations

import datetime
import logging
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable

from app.scanners.set_3_scanners.schemas.dividend import (
    SCANNER_ID,
    AnnualDividend,
    CutRiskAssessment,
    DividendConsistency,
    DividendDataAvailability,
    DividendFilters,
    DividendGrowth,
    DividendMethodology,
    DividendPayment,
    DividendScore,
    DividendStockResult,
    DividendSummary,
    PaymentFrequency,
    ScoreComponent,
    ScoreWeight,
    SustainabilityAssessment,
)
from app.scanners.set_3_scanners.services.dividend_data_service import DividendInputs

logger = logging.getLogger(__name__)

CALCULATION_VERSION = "divscreen-1.0.0"
DESCRIPTOR_NAME = "Dividend Stock Screener"

SPECIAL_DIVIDEND_MULTIPLE = 3.0  # a payment above 3x the median payment is a special dividend
CUT_TOLERANCE = 0.01  # annual totals within 1 % of the previous year are not a cut
RECENT_CUT_THRESHOLD = 0.05  # latest annual total / payment more than 5 % lower = a cut
MAX_HISTORY_RETURNED = 24
CONSISTENCY_TARGET_YEARS = 10
HIGH_YIELD_WARNING_PCT = 8.0

WEIGHTS = {
    "yield": 20.0,
    "payout": 20.0,
    "growth": 15.0,
    "consistency": 20.0,
    "coverage": 15.0,
    "cut_risk": 10.0,
}

METHODOLOGY = DividendMethodology(
    version=CALCULATION_VERSION,
    weights=[
        ScoreWeight(name="yield", max_points=20, description=(
            "Rises linearly to 4 %, flat to 6 %, then reduced (12 at 6-8 %, 6 above 8 %) because "
            "very high yields often signal a market-expected cut.")),
        ScoreWeight(name="payout", max_points=20, description=(
            "Share of earnings paid out: <=40 % 20, <=60 % 16, <=75 % 12, <=90 % 6, <=100 % 2, "
            ">100 % or negative earnings 0.")),
        ScoreWeight(name="growth", max_points=15, description=(
            "Compound annual growth of the yearly dividend over the complete calendar years "
            "available: >=10 % 15, >=5 % 12, >=2 % 8, >=0 % 5, shrinking 0.")),
        ScoreWeight(name="consistency", max_points=20, description=(
            "Most recent consecutive years without a cut relative to the years of history available "
            "(needs at least 2 complete years).")),
        ScoreWeight(name="coverage", max_points=15, description=(
            "Trailing EPS divided by the annual dividend: >=2x 15, >=1.5x 12, >=1.2x 8, >=1.0x 4, "
            "below 1x or negative EPS 0.")),
        ScoreWeight(name="cut_risk", max_points=10, description="Low risk 10, moderate 5, high 0."),
    ],
    definitions=[
        "dividendYieldPct = annual dividend / current price x 100 (falls back to the stored provider yield).",
        "annualDividend = provider annual dividend rate, else the sum of regular payments in the last 12 months.",
        "payoutRatioPct = provider payout ratio x 100, else annual dividend / trailing EPS x 100.",
        "dividendGrowth.cagrPct = compound annual growth of yearly dividend totals over complete "
        "calendar years; a partial first year is dropped; special dividends are excluded.",
        "consistency.yearsWithoutCut = most recent consecutive years whose total was not more than "
        "1 % below the previous year; consecutivePaymentYears = consecutive years with any payment.",
        "frequency is derived from the median gap between the latest regular payments.",
        "sustainability: points from payout ratio (40), EPS coverage (30), dividend history (20) and "
        "earnings trend (10), normalised over what is available; strong >=75, adequate >=55, weak >=35, "
        "else at_risk. Negative earnings -> at_risk; payout >100 % or a recent cut caps it at weak.",
        "cutRisk: additive risk points (payout >100 % +35, payout 90-100 % +25, payout 75-90 % +12, "
        "negative EPS +30, EPS coverage <1x +20, recent cut +30, overdue payment +25, earnings down "
        ">20 % +10, yield >8 % +10); low <20, moderate <45, else high.",
        "A history shorter than the company's real one limits growth / consistency "
        "(consistency.coverageLimited = true).",
    ],
)


# ---------------------------------------------------------------------------
# History helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Payment:
    date: datetime.date
    amount: float
    special: bool = False


def parse_history(rows: Iterable[dict]) -> list[Payment]:
    """Normalise raw history rows, drop invalid ones, flag special dividends."""
    parsed: list[tuple[datetime.date, float]] = []
    for row in rows:
        try:
            d = datetime.date.fromisoformat(str(row.get("ex_date"))[:10])
            a = float(row.get("amount"))
        except (TypeError, ValueError):
            continue
        if a > 0 and a == a:
            parsed.append((d, a))
    parsed.sort(key=lambda p: p[0])
    if not parsed:
        return []
    median = statistics.median(a for _, a in parsed)
    return [Payment(d, a, special=len(parsed) >= 4 and a > SPECIAL_DIVIDEND_MULTIPLE * median)
            for d, a in parsed]


def annual_totals(payments: list[Payment]) -> dict[int, tuple[float, int]]:
    """{year: (sum of regular payments, count)} - special dividends excluded."""
    totals: dict[int, list] = defaultdict(lambda: [0.0, 0])
    for p in payments:
        if p.special:
            continue
        totals[p.date.year][0] += p.amount
        totals[p.date.year][1] += 1
    return {y: (round(v[0], 6), v[1]) for y, v in totals.items()}


def complete_years(
    totals: dict[int, tuple[float, int]], today: datetime.date
) -> list[tuple[int, float, int]]:
    """Calendar years that are finished and not obviously partial, oldest first.

    The current (unfinished) year is dropped. The FIRST year is dropped when it holds fewer
    payments than the typical later year (the history may start mid-year)."""
    years = sorted(y for y in totals if y < today.year)
    out = [(y, totals[y][0], totals[y][1]) for y in years]
    if len(out) >= 3:
        typical = statistics.median(c for _, _, c in out[1:])
        if out[0][2] < typical:
            out = out[1:]
    return out


def contiguous_recent_run(years: list[tuple[int, float, int]], latest_year: int) -> list[tuple[int, float, int]]:
    """The most recent run of consecutive calendar years ending at ``latest_year``."""
    by_year = {y: (y, t, c) for y, t, c in years}
    run: list[tuple[int, float, int]] = []
    y = latest_year
    while y in by_year and by_year[y][1] > 0:
        run.append(by_year[y])
        y -= 1
    return list(reversed(run))


def compute_growth(years: list[tuple[int, float, int]]) -> DividendGrowth:
    """CAGR over the longest contiguous recent stretch of complete years."""
    if len(years) < 2:
        return DividendGrowth(years_used=len(years))
    run = contiguous_recent_run(years, years[-1][0])
    if len(run) < 2:
        return DividendGrowth(years_used=len(run))
    first, last = run[0], run[-1]
    span = last[0] - first[0]
    cagr = (last[1] / first[1]) ** (1.0 / span) - 1.0 if first[1] > 0 and span > 0 else None
    yoy = last[1] / run[-2][1] - 1.0 if run[-2][1] > 0 else None
    return DividendGrowth(
        cagr_pct=round(cagr * 100, 2) if cagr is not None else None,
        latest_yoy_pct=round(yoy * 100, 2) if yoy is not None else None,
        years_used=len(run),
        start_year=first[0],
        end_year=last[0],
        basis=f"compound annual growth of yearly dividend totals {first[0]}-{last[0]}",
    )


def compute_consistency(
    years: list[tuple[int, float, int]], today: datetime.date, *, truncated: bool
) -> DividendConsistency:
    latest_expected = today.year - 1
    run = contiguous_recent_run(years, latest_expected)
    payment_years = len(run)
    without_cut = growth_years = 0
    if run:
        without_cut = 1
        for i in range(len(run) - 1, 0, -1):
            if run[i][1] >= run[i - 1][1] * (1 - CUT_TOLERANCE):
                without_cut += 1
            else:
                break
        for i in range(len(run) - 1, 0, -1):
            if run[i][1] > run[i - 1][1] * 1.001:
                growth_years += 1
            else:
                break
        # the run counted from the latest year: without_cut counts years, trim to the actual chain
        without_cut = min(without_cut, payment_years)
    return DividendConsistency(
        history_years_available=len(years),
        consecutive_payment_years=payment_years,
        years_without_cut=without_cut,
        years_of_growth=growth_years,
        coverage_limited=truncated or len(years) < CONSISTENCY_TARGET_YEARS,
    )


def detect_frequency(payments: list[Payment]) -> PaymentFrequency:
    regular = [p for p in payments if not p.special]
    if not regular:
        return PaymentFrequency()
    last = regular[-1]
    if len(regular) < 3:
        return PaymentFrequency(label="unknown", last_payment_date=last.date.isoformat(),
                                last_payment_amount=round(last.amount, 6))
    recent = regular[-9:]
    gaps = [(b.date - a.date).days for a, b in zip(recent, recent[1:])]
    median_gap = statistics.median(gaps)
    if median_gap <= 45:
        label = "monthly"
    elif 60 <= median_gap <= 120:
        label = "quarterly"
    elif 150 <= median_gap <= 220:
        label = "semi_annual"
    elif 300 <= median_gap <= 430:
        label = "annual"
    else:
        label = "irregular"
    return PaymentFrequency(
        label=label,
        payments_per_year=round(365.0 / median_gap, 1) if median_gap > 0 else None,
        last_payment_date=last.date.isoformat(),
        last_payment_amount=round(last.amount, 6),
    )


def trailing_twelve_month_total(payments: list[Payment], today: datetime.date) -> float | None:
    cutoff = today - datetime.timedelta(days=365)
    total = sum(p.amount for p in payments if not p.special and cutoff < p.date <= today)
    return round(total, 6) if total > 0 else None


def _recent_cut_reasons(
    payments: list[Payment], years: list[tuple[int, float, int]], today: datetime.date
) -> list[str]:
    reasons: list[str] = []
    if len(years) >= 2 and years[-1][0] == years[-2][0] + 1 and years[-2][1] > 0:
        drop = 1 - years[-1][1] / years[-2][1]
        if drop > RECENT_CUT_THRESHOLD:
            reasons.append(f"annual dividend total {years[-1][0]} is {drop * 100:.0f}% below {years[-2][0]}")
    regular = [p for p in payments if not p.special]
    if len(regular) >= 2 and regular[-1].amount < regular[-2].amount * (1 - RECENT_CUT_THRESHOLD):
        reasons.append("the latest regular payment is lower than the one before")
    return reasons


def _payment_overdue(freq: PaymentFrequency, today: datetime.date) -> bool:
    if freq.last_payment_date is None or freq.payments_per_year is None or freq.payments_per_year <= 0:
        return False
    gap = 365.0 / freq.payments_per_year
    days_since = (today - datetime.date.fromisoformat(freq.last_payment_date)).days
    return days_since > gap * 1.6 + 30


# ---------------------------------------------------------------------------
# Component metrics
# ---------------------------------------------------------------------------


def _payout_pct(inp: DividendInputs, annual_dividend: float | None) -> tuple[float | None, str | None]:
    pr = inp.payout_ratio_fraction
    if pr is not None and pr > 0:
        return round(pr * 100, 2), "provider payout ratio"
    if annual_dividend and inp.eps_trailing and inp.eps_trailing > 0:
        return round(annual_dividend / inp.eps_trailing * 100, 2), "annual dividend / trailing EPS"
    return None, None


def _yield_pct(inp: DividendInputs, annual_dividend: float | None) -> tuple[float | None, str | None]:
    if annual_dividend and inp.current_price and inp.current_price > 0:
        return round(annual_dividend / inp.current_price * 100, 3), "annual dividend / current price"
    if inp.dividend_yield_fraction and inp.dividend_yield_fraction > 0:
        return round(inp.dividend_yield_fraction * 100, 3), "stored provider yield"
    return None, None


def assess_sustainability(
    *, payout_pct: float | None, eps: float | None, annual_dividend: float | None,
    consistency: DividendConsistency, recent_cut: bool, earnings_growth: float | None,
) -> SustainabilityAssessment:
    factors: list[str] = []
    earned = available = 0.0

    coverage = None
    if eps is not None and annual_dividend and annual_dividend > 0:
        coverage = round(eps / annual_dividend, 2)

    if payout_pct is not None:
        available += 40
        earned += (40 if payout_pct <= 40 else 32 if payout_pct <= 60 else 24 if payout_pct <= 75
                   else 12 if payout_pct <= 90 else 5 if payout_pct <= 100 else 0)
        factors.append(f"payout ratio {payout_pct:.0f}% of earnings")
    if coverage is not None or (eps is not None and eps <= 0):
        available += 30
        if eps is not None and eps <= 0:
            factors.append("trailing earnings are not positive")
        else:
            earned += 30 if coverage >= 2 else 24 if coverage >= 1.5 else 16 if coverage >= 1.2 else 8 if coverage >= 1 else 0
            factors.append(f"EPS covers the dividend {coverage:.1f}x")
    if consistency.history_years_available >= 2:
        available += 20
        if recent_cut or consistency.years_without_cut < 2:
            factors.append("a recent dividend cut / interruption is visible in the history")
        else:
            span = consistency.years_without_cut
            earned += 20 if span >= 3 else 12
            factors.append(f"{span} years without a cut")
    if earnings_growth is not None:
        available += 10
        earned += 10 if earnings_growth >= 0 else 5 if earnings_growth >= -0.2 else 0
        factors.append(f"earnings growth {earnings_growth * 100:+.0f}%")

    if available == 0 or (payout_pct is None and coverage is None and not (eps is not None and eps <= 0)):
        return SustainabilityAssessment(
            classification="unknown", eps_coverage=coverage, points=None,
            factors=factors + ["not enough payout / earnings data to assess sustainability"],
        )
    points = round(earned / available * 100)
    cls = "strong" if points >= 75 else "adequate" if points >= 55 else "weak" if points >= 35 else "at_risk"
    if eps is not None and eps <= 0:
        cls = "at_risk"
    elif (payout_pct is not None and payout_pct > 100) or recent_cut:
        cls = cls if cls in ("weak", "at_risk") else "weak"
    return SustainabilityAssessment(classification=cls, eps_coverage=coverage, points=points, factors=factors)


def assess_cut_risk(
    *, payout_pct: float | None, eps: float | None, eps_coverage: float | None,
    cut_reasons: list[str], overdue: bool, earnings_growth: float | None,
    yield_pct: float | None, has_history: bool,
) -> CutRiskAssessment:
    factors: list[str] = []
    points = 0
    assessed = False
    if payout_pct is not None:
        assessed = True
        if payout_pct > 100:
            points += 35; factors.append("payout ratio above 100%")
        elif payout_pct > 90:
            points += 25; factors.append("payout ratio above 90%")
        elif payout_pct > 75:
            points += 12; factors.append("payout ratio above 75%")
    if eps is not None:
        assessed = True
        if eps <= 0:
            points += 30; factors.append("trailing earnings are not positive")
        elif eps_coverage is not None and eps_coverage < 1:
            points += 20; factors.append("earnings do not cover the dividend")
    if cut_reasons:
        assessed = True
        points += 30
        factors.extend(cut_reasons)
    elif has_history:
        assessed = True
    if overdue:
        assessed = True
        points += 25; factors.append("expected payment is overdue (possible suspension)")
    if earnings_growth is not None and earnings_growth < -0.2:
        points += 10; factors.append(f"earnings down {abs(earnings_growth) * 100:.0f}%")
    if yield_pct is not None and yield_pct > HIGH_YIELD_WARNING_PCT:
        points += 10; factors.append(f"unusually high yield ({yield_pct:.1f}%)")
    if not assessed:
        return CutRiskAssessment(level="unknown", points=None,
                                 factors=["not enough payout, earnings or history data"])
    points = min(points, 100)
    level = "low" if points < 20 else "moderate" if points < 45 else "high"
    if not factors:
        factors.append("no warning signs in the available data")
    return CutRiskAssessment(level=level, points=points, factors=factors)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _yield_points(y: float) -> float:
    if y <= 0:
        return 0.0
    if y < 4:
        return WEIGHTS["yield"] * y / 4.0
    if y <= 6:
        return WEIGHTS["yield"]
    if y <= 8:
        return 12.0
    return 6.0


def _payout_points(p: float) -> float:
    return 20.0 if p <= 40 else 16.0 if p <= 60 else 12.0 if p <= 75 else 6.0 if p <= 90 else 2.0 if p <= 100 else 0.0


def _growth_points(c: float) -> float:
    return 15.0 if c >= 10 else 12.0 if c >= 5 else 8.0 if c >= 2 else 5.0 if c >= 0 else 0.0


def _coverage_points(c: float) -> float:
    return 15.0 if c >= 2 else 12.0 if c >= 1.5 else 8.0 if c >= 1.2 else 4.0 if c >= 1 else 0.0


def build_score(
    *, yield_pct: float | None, payout_pct: float | None, eps: float | None,
    growth: DividendGrowth, consistency: DividendConsistency,
    sustainability: SustainabilityAssessment, cut_risk: CutRiskAssessment,
) -> DividendScore:
    comps: list[ScoreComponent] = []

    def add(name: str, earned: float | None, detail: str) -> None:
        comps.append(ScoreComponent(
            name=name, earned=round(earned, 2) if earned is not None else None,
            max_points=WEIGHTS[name], status="scored" if earned is not None else "unavailable",
            detail=detail,
        ))

    if yield_pct is None:
        add("yield", None, "dividend yield could not be determined")
    else:
        add("yield", _yield_points(yield_pct), f"yield {yield_pct:.2f}%")

    if eps is not None and eps <= 0:
        add("payout", 0.0, "trailing earnings are not positive, so the payout is not covered")
    elif payout_pct is None:
        add("payout", None, "payout ratio could not be determined")
    else:
        add("payout", _payout_points(payout_pct), f"payout ratio {payout_pct:.0f}%")

    if growth.cagr_pct is None:
        add("growth", None, "fewer than 2 complete years of dividend history")
    else:
        add("growth", _growth_points(growth.cagr_pct),
            f"{growth.cagr_pct:+.1f}% a year over {growth.years_used} years")

    if consistency.history_years_available < 2 or consistency.consecutive_payment_years == 0:
        add("consistency", None if consistency.history_years_available < 2 else 0.0,
            "fewer than 2 complete years of history" if consistency.history_years_available < 2
            else "no payment in the most recent complete year")
    else:
        denom = min(CONSISTENCY_TARGET_YEARS, max(consistency.history_years_available, 1))
        ratio = min(1.0, consistency.years_without_cut / denom)
        add("consistency", WEIGHTS["consistency"] * ratio,
            f"{consistency.years_without_cut} of {denom} available years without a cut")

    if eps is not None and eps <= 0:
        add("coverage", 0.0, "trailing EPS is not positive")
    elif sustainability.eps_coverage is None:
        add("coverage", None, "EPS coverage could not be determined")
    else:
        add("coverage", _coverage_points(sustainability.eps_coverage),
            f"EPS covers the dividend {sustainability.eps_coverage:.1f}x")

    if cut_risk.level == "unknown":
        add("cut_risk", None, "cut risk could not be assessed")
    else:
        add("cut_risk", {"low": 10.0, "moderate": 5.0, "high": 0.0}[cut_risk.level],
            f"cut risk {cut_risk.level}")

    scored = [c for c in comps if c.status == "scored"]
    available = sum(c.max_points for c in scored)
    coverage_pct = round(available / sum(WEIGHTS.values()) * 100, 1)
    overall = round(sum(c.earned for c in scored) / available * 100, 1) if available else None
    reliability = "high" if coverage_pct >= 80 else "medium" if coverage_pct >= 50 else "low"
    return DividendScore(overall=overall, coverage_pct=coverage_pct, reliability=reliability, components=comps)


# ---------------------------------------------------------------------------
# One stock
# ---------------------------------------------------------------------------


def error_result(symbol: str, message: str) -> DividendStockResult:
    return DividendStockResult(symbol=symbol, calculation_status="error", error=message,
                               data_availability=DividendDataAvailability(status="unavailable"))


def analyze_inputs(inp: DividendInputs, today: datetime.date | None = None) -> DividendStockResult:
    """Compute every dividend metric, assessment and the score for ONE stock.
    Missing data yields nulls and warnings, never invented values."""
    today = today or datetime.datetime.now(datetime.timezone.utc).date()
    base = dict(symbol=inp.symbol, company_name=inp.company_name, sector=inp.sector,
                industry=inp.industry, current_price=inp.current_price)

    if not inp.has_data:
        return DividendStockResult(
            **base, calculation_status="unavailable", warnings=list(inp.messages),
            data_availability=DividendDataAvailability(
                status="unavailable", messages=list(inp.messages),
                missing_fields=["dividend_data"]),
        )

    payments = parse_history(inp.history)
    regular = [p for p in payments if not p.special]
    ttm = trailing_twelve_month_total(payments, today)
    if inp.dividend_rate:
        annual_dividend, annual_basis = round(inp.dividend_rate, 6), "provider annual dividend rate"
    elif ttm:
        annual_dividend, annual_basis = ttm, "sum of regular payments in the last 12 months"
    else:
        annual_dividend, annual_basis = None, None

    recent_payment = bool(regular) and (today - regular[-1].date).days <= 400
    pays = bool(annual_dividend) and (bool(inp.dividend_rate) or recent_payment)
    warnings = list(inp.messages)

    avail = DividendDataAvailability(
        source=inp.source, fetched_at=inp.fetched_at, price_source=inp.price_source,
        messages=list(inp.messages),
    )

    if not pays:
        avail.status = "complete"
        return DividendStockResult(
            **base, pays_dividend=False, calculation_status="non_payer",
            data_availability=avail,
            warnings=warnings + ["No current dividend was found for this stock."],
            frequency=detect_frequency(payments),
        )

    specials = [p for p in payments if p.special]
    if specials:
        warnings.append(f"{len(specials)} special (one-off) dividend(s) were excluded from totals and growth.")

    totals = annual_totals(payments)
    years = complete_years(totals, today)
    truncated = len(inp.history) >= inp.history_limit
    growth = compute_growth(years)
    consistency = compute_consistency(years, today, truncated=truncated)
    frequency = detect_frequency(payments)
    yield_pct, yield_basis = _yield_pct(inp, annual_dividend)
    payout_pct, payout_basis = _payout_pct(inp, annual_dividend)
    if inp.payout_ratio_fraction is not None and inp.payout_ratio_fraction > 5:
        warnings.append("The provider payout ratio looks implausibly high and should be treated with care.")

    cut_reasons = _recent_cut_reasons(payments, years, today)
    overdue = _payment_overdue(frequency, today)
    if consistency.consecutive_payment_years == 0 and years:
        warnings.append("No dividend was paid in the most recent complete calendar year.")
    if yield_pct is not None and yield_pct > HIGH_YIELD_WARNING_PCT:
        warnings.append("Unusually high yield: check sustainability before relying on it.")

    sustainability = assess_sustainability(
        payout_pct=payout_pct, eps=inp.eps_trailing, annual_dividend=annual_dividend,
        consistency=consistency, recent_cut=bool(cut_reasons), earnings_growth=inp.earnings_growth,
    )
    cut_risk = assess_cut_risk(
        payout_pct=payout_pct, eps=inp.eps_trailing, eps_coverage=sustainability.eps_coverage,
        cut_reasons=cut_reasons, overdue=overdue, earnings_growth=inp.earnings_growth,
        yield_pct=yield_pct, has_history=consistency.history_years_available >= 2,
    )
    score = build_score(
        yield_pct=yield_pct, payout_pct=payout_pct, eps=inp.eps_trailing, growth=growth,
        consistency=consistency, sustainability=sustainability, cut_risk=cut_risk,
    )

    missing = []
    if inp.current_price is None:
        missing.append("current_price")
    if yield_pct is None:
        missing.append("dividend_yield")
    if payout_pct is None and not (inp.eps_trailing is not None and inp.eps_trailing <= 0):
        missing.append("payout_ratio")
    if inp.eps_trailing is None:
        missing.append("eps_trailing")
    if growth.cagr_pct is None:
        missing.append("dividend_growth")
    if consistency.history_years_available < 2:
        missing.append("dividend_history")
    if consistency.coverage_limited:
        warnings.append(
            "The stored dividend history is limited, so growth and consistency cover only the "
            f"{consistency.history_years_available} complete year(s) available."
        )
    avail.missing_fields = missing
    avail.status = "complete" if not missing else "partial"

    return DividendStockResult(
        **base,
        pays_dividend=True,
        dividend_yield_pct=yield_pct, dividend_yield_basis=yield_basis,
        annual_dividend=annual_dividend, annual_dividend_basis=annual_basis,
        payout_ratio_pct=payout_pct, payout_ratio_basis=payout_basis,
        dividend_growth=growth, consistency=consistency, frequency=frequency,
        history=[DividendPayment(ex_date=p.date.isoformat(), amount=round(p.amount, 6))
                 for p in payments[-MAX_HISTORY_RETURNED:]],
        annual_totals=[AnnualDividend(year=y, total=round(t, 4), payments=c) for y, t, c in years],
        sustainability=sustainability, cut_risk=cut_risk, score=score,
        data_availability=avail, warnings=warnings,
        calculation_status="complete" if not missing else "partial",
    )


# ---------------------------------------------------------------------------
# Universe scan, ranking, filters
# ---------------------------------------------------------------------------


def rank_results(results: list[DividendStockResult]) -> list[DividendStockResult]:
    """Order by overall score (high first, unscored last), then symbol; competition ranks."""
    scored = sorted((r for r in results if r.score.overall is not None),
                    key=lambda r: (-r.score.overall, r.symbol))
    rest = sorted((r for r in results if r.score.overall is None), key=lambda r: r.symbol)
    prev_score, prev_rank = None, 0
    for pos, r in enumerate(scored, start=1):
        if r.score.overall != prev_score:
            prev_rank, prev_score = pos, r.score.overall
        r.rank = prev_rank
    for r in rest:
        r.rank = None
    return scored + rest


def summarize(results: list[DividendStockResult], *, live_fallback_count: int = 0,
              skipped_live_fallback: int = 0) -> DividendSummary:
    status = Counter(r.calculation_status for r in results)
    return DividendSummary(
        requested=len(results),
        dividend_payers=sum(1 for r in results if r.pays_dividend),
        non_payers=status.get("non_payer", 0),
        complete=status.get("complete", 0),
        partial=status.get("partial", 0),
        unavailable=status.get("unavailable", 0),
        error=status.get("error", 0),
        source_counts=dict(Counter(r.data_availability.source for r in results
                                   if r.data_availability.source)),
        live_fallback_count=live_fallback_count,
        skipped_live_fallback=skipped_live_fallback,
    )


def scan_universe(
    members: list, inputs: dict[str, DividendInputs], today: datetime.date | None = None
) -> list[DividendStockResult]:
    """Analyse every member independently (an exception for one becomes an ``error`` result)."""
    out: list[DividendStockResult] = []
    for m in members:
        sym = str(m.symbol).upper()
        try:
            inp = inputs.get(sym) or DividendInputs(
                symbol=sym, company_name=getattr(m, "name", None), sector=getattr(m, "sector", None),
                industry=getattr(m, "industry", None), messages=["No dividend inputs were loaded."])
            out.append(analyze_inputs(inp, today))
        except Exception:  # noqa: BLE001 - per-symbol isolation boundary
            logger.exception("Dividend screen failed for %s", sym)
            out.append(error_result(sym, "Calculation failed unexpectedly for this stock."))
    return rank_results(out)


@dataclass
class FilterSpec:
    min_yield: float | None = None
    max_payout_ratio: float | None = None
    min_dividend_growth: float | None = None
    min_consistency_years: int | None = None
    dividend_payers_only: bool = True
    sustainability: list[str] = field(default_factory=list)
    cut_risk: list[str] = field(default_factory=list)
    sector: str | None = None
    sort: str = "score"


def apply_filters(
    results: list[DividendStockResult], spec: FilterSpec
) -> tuple[list[DividendStockResult], dict[str, int]]:
    """Filter and sort. A stock lacking the data a filter needs is excluded by that filter
    (it cannot be verified to qualify) and counted in ``excluded_by``."""
    excluded: Counter = Counter()
    kept: list[DividendStockResult] = []
    for r in results:
        if spec.dividend_payers_only and r.pays_dividend is not True:
            excluded["dividend_payers_only"] += 1
            continue
        if spec.sector and (r.sector or "").lower() != spec.sector.lower():
            excluded["sector"] += 1
            continue
        checks = (
            ("min_yield", spec.min_yield, r.dividend_yield_pct, lambda v, t: v >= t),
            ("max_payout_ratio", spec.max_payout_ratio, r.payout_ratio_pct, lambda v, t: v <= t),
            ("min_dividend_growth", spec.min_dividend_growth, r.dividend_growth.cagr_pct, lambda v, t: v >= t),
            ("min_consistency_years", spec.min_consistency_years,
             r.consistency.years_without_cut if r.consistency.history_years_available >= 2 else None,
             lambda v, t: v >= t),
        )
        failed = None
        for name, threshold, value, ok in checks:
            if threshold is not None and (value is None or not ok(value, threshold)):
                failed = name
                break
        if failed is None and spec.sustainability and r.sustainability.classification not in spec.sustainability:
            failed = "sustainability"
        if failed is None and spec.cut_risk and r.cut_risk.level not in spec.cut_risk:
            failed = "cut_risk"
        if failed:
            excluded[failed] += 1
            continue
        kept.append(r)

    key = {
        "score": lambda r: (r.score.overall is None, -(r.score.overall or 0), r.symbol),
        "yield": lambda r: (r.dividend_yield_pct is None, -(r.dividend_yield_pct or 0), r.symbol),
        "growth": lambda r: (r.dividend_growth.cagr_pct is None, -(r.dividend_growth.cagr_pct or 0), r.symbol),
        "payout": lambda r: (r.payout_ratio_pct is None, r.payout_ratio_pct or 0, r.symbol),
        "symbol": lambda r: r.symbol,
    }[spec.sort]
    kept.sort(key=key)
    return kept, dict(excluded)


def filters_model(spec: FilterSpec, excluded_by: dict[str, int]) -> DividendFilters:
    return DividendFilters(
        min_yield=spec.min_yield, max_payout_ratio=spec.max_payout_ratio,
        min_dividend_growth=spec.min_dividend_growth,
        min_consistency_years=spec.min_consistency_years,
        dividend_payers_only=spec.dividend_payers_only,
        sustainability=list(spec.sustainability), cut_risk=list(spec.cut_risk),
        sector=spec.sector, sort=spec.sort, excluded_by=excluded_by,
    )


NOTES = [
    "Screening analytics only - not investment advice and not a guarantee of future dividends.",
    "Dividend data comes from the stored Yahoo Finance snapshots of the existing stock-details "
    "ingestion (PostgreSQL first); Yahoo is called live only for symbols with no stored data "
    "(bounded per scan). EODHD is not used.",
    "Ranking is by the overall dividend score, never by yield alone; see `methodology`.",
    "A stock lacking the data a filter needs (e.g. no payout ratio with maxPayoutRatio set) is "
    "excluded by that filter; `filtersApplied.excludedBy` counts the exclusions per filter.",
    "Missing inputs are returned as null with `dataAvailability.missingFields` / `warnings`; "
    "they are never replaced by 0.",
]

__all__ = [
    "SCANNER_ID", "CALCULATION_VERSION", "METHODOLOGY", "NOTES", "FilterSpec",
    "analyze_inputs", "apply_filters", "filters_model", "scan_universe", "summarize",
    "rank_results", "parse_history",
]
