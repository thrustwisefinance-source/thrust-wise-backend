"""
Set 3 - QUANTITATIVE strategies.

Statistical, mathematical, stochastic and quantitative investment models.
Register every new quantitative strategy in ``QUANTITATIVE_STRATEGIES`` at the
bottom of this file (and add its field to ``QuantitativeSet3Strategies`` in
schemas/strategy_set3.py).

Strategy 1: Randomized Investment Simulation (Antifragility Experiment)
-----------------------------------------------------------------------
An EXPERIMENTAL STOCHASTIC SIMULATION - not a technical indicator, not a
trading signal and not a recommendation. Each iteration is an independent
portfolio (own cash and share balance) that makes a random buy / sell / hold
decision with a random size on every trading day. Results are compared with
Buy & Hold of the same asset (and of a benchmark) over the same window,
capital and cost model.

The experiment is inspired by Taleb's "Antifragile" discussion of
randomness. Nothing here tests, proves or disproves that theory: a
simulation on one price history cannot do so. It only reports how a
distribution of randomly-traded portfolios compared with Buy & Hold on this
particular history.

Modelling assumptions (all echoed in the response ``notes``)
* Price: adjusted close for both the simulations and Buy & Hold.
* Execution: all orders fill at that day's close price. The random draws
  never look at prices (or any future data), so there is no look-ahead bias;
  prices only cap the order size (affordability), at the fill price itself.
* Whole shares only. Buy size <= ``max_purchase_allocation_percent`` of cash;
  sell size <= ``max_sell_percent`` of held shares; the actual size is a
  uniform random integer up to that bound. No leverage, no shorting.
* Commission = ``commission_percent`` of trade value + ``commission_per_trade``
  flat, paid on every executed trade by the simulations AND by Buy & Hold's
  single entry trade.
* Idle cash earns no interest (Buy & Hold is invested from day one, so part
  of any gap is simply time in the market).
* No taxes, slippage, dividends beyond what adjusted prices embed, or
  end-of-period liquidation (everyone is marked to market on the last day).
* Randomness: one ``numpy.random.SeedSequence`` is spawned into one child
  stream per iteration, so iterations are independent and iteration k is the
  same no matter how many iterations are requested.
"""

from __future__ import annotations

import math
import secrets
from functools import lru_cache

import numpy as np
import pandas as pd

from app.schemas.strategy_set3 import (
    BayesianParams,
    ControlChartParams,
    RandomizedSimulationParams,
)
from app.strategies.set_3_strategies.common import (
    Set3Context,
    Set3Strategy,
    Set3StrategyUnavailable,
    annualized_return_pct,
    downsample_indices,
    max_drawdown_pct,
    rnd,
    slice_dates,
    to_jsonable,
    years_between,
)
from app.strategies.set_3_strategies.services.calculation_service import (
    compute_returns,
    student_t_cdf,
    student_t_lower_tail_mean,
    student_t_pdf,
    student_t_ppf,
)

STRATEGY_NAME = "Randomized Investment Simulation (Antifragility Experiment)"
MIN_TRADING_DAYS = 20
PRICE_BASIS = "adjusted_close"
EXECUTION_ASSUMPTION = "same-day close; random decisions use no price information"


# ---------------------------------------------------------------------------
# Core simulation (pure numpy; no I/O)
# ---------------------------------------------------------------------------


def _max_affordable_shares(
    budget: np.ndarray, price: float, rate: float, flat: float
) -> np.ndarray:
    """Largest whole share count whose price + commission fits in ``budget``."""
    unit = price * (1.0 + rate)
    return np.floor(np.maximum(budget - flat, 0.0) / unit).astype(np.int64)


def simulate_random_portfolios(
    prices: np.ndarray,
    *,
    initial_capital: float,
    buy_probability: float,
    sell_probability: float,
    max_purchase_fraction: float,
    max_sell_fraction: float,
    iterations: int,
    seed: int,
    commission_rate: float,
    commission_flat: float,
) -> dict[str, np.ndarray]:
    """
    Run ``iterations`` independent random portfolios over ``prices``.

    The loop is over days and vectorised over iterations; every iteration owns
    its cash / share balance and its own random stream.

    Returns arrays: ``equity`` (iterations x days), ``cash`` / ``shares`` (final
    balances), ``min_cash`` / ``min_shares`` (lowest balance ever held - used
    to prove the no-negative invariants), ``buys`` / ``sells`` /
    ``commission`` per iteration.
    """
    n_days = len(prices)
    children = np.random.SeedSequence(seed).spawn(iterations)
    # draws[i, t] = (action roll, size roll) for iteration i on day t
    draws = np.stack(
        [np.random.Generator(np.random.PCG64(c)).random((n_days, 2)) for c in children]
    )

    cash = np.full(iterations, float(initial_capital))
    shares = np.zeros(iterations, dtype=np.int64)
    buys = np.zeros(iterations, dtype=np.int64)
    sells = np.zeros(iterations, dtype=np.int64)
    commission = np.zeros(iterations)
    equity = np.empty((iterations, n_days))
    min_cash = cash.copy()
    min_shares = shares.copy()
    sell_threshold = buy_probability + sell_probability

    for t in range(n_days):
        price = float(prices[t])
        action_roll = draws[:, t, 0]
        size_roll = draws[:, t, 1]
        want_buy = action_roll < buy_probability
        want_sell = (~want_buy) & (action_roll < sell_threshold)

        # ---- buys: spend at most max_purchase_fraction of available cash
        max_buy = _max_affordable_shares(
            cash * max_purchase_fraction, price, commission_rate, commission_flat
        )
        buy_qty = np.where(
            want_buy & (max_buy >= 1), 1 + np.floor(size_roll * max_buy), 0
        ).astype(np.int64)
        buy_value = buy_qty * price
        buy_fee = np.where(buy_qty > 0, buy_value * commission_rate + commission_flat, 0.0)

        # ---- sells: sell at most max_sell_fraction of held shares
        max_sell = np.floor(shares * max_sell_fraction).astype(np.int64)
        sell_qty = np.where(
            want_sell & (max_sell >= 1), 1 + np.floor(size_roll * max_sell), 0
        ).astype(np.int64)
        sell_value = sell_qty * price
        sell_fee = np.where(sell_qty > 0, sell_value * commission_rate + commission_flat, 0.0)
        # A flat fee larger than the proceeds must never push cash below zero.
        sell_qty = np.where(cash + sell_value - sell_fee >= 0, sell_qty, 0)
        sell_value = sell_qty * price
        sell_fee = np.where(sell_qty > 0, sell_fee, 0.0)

        # buy and sell are mutually exclusive per day (want_sell excludes want_buy)
        cash = cash - buy_value - buy_fee + sell_value - sell_fee
        # float round-off guard only (affordability already guarantees >= 0)
        cash = np.maximum(cash, 0.0)
        shares = shares + buy_qty - sell_qty
        buys += buy_qty > 0
        sells += sell_qty > 0
        commission += buy_fee + sell_fee

        equity[:, t] = cash + shares * price
        min_cash = np.minimum(min_cash, cash)
        min_shares = np.minimum(min_shares, shares)

    return {
        "equity": equity,
        "cash": cash,
        "shares": shares,
        "buys": buys,
        "sells": sells,
        "commission": commission,
        "min_cash": min_cash,
        "min_shares": min_shares,
    }


def buy_and_hold(
    prices: np.ndarray, *, initial_capital: float, commission_rate: float, commission_flat: float
) -> dict:
    """Buy as many whole shares as possible on day 1 (same costs), then hold."""
    first = float(prices[0])
    unit = first * (1.0 + commission_rate)
    shares = int(max(initial_capital - commission_flat, 0.0) // unit)
    fee = shares * first * commission_rate + (commission_flat if shares > 0 else 0.0)
    cash = max(initial_capital - shares * first - fee, 0.0)
    equity = cash + shares * np.asarray(prices, dtype=float)
    return {"equity": equity, "shares": shares, "commission": fee}


def _bh_result(symbol: str, bh: dict, capital: float, years: float) -> dict:
    final = float(bh["equity"][-1])
    total = final / capital - 1.0
    return {
        "symbol": symbol,
        "initial_capital": rnd(capital),
        "shares": int(bh["shares"]),
        "final_value": rnd(final),
        "total_return_percent": rnd(total * 100),
        "annualized_return_percent": rnd(annualized_return_pct(total, years)),
        "max_drawdown_percent": rnd(max_drawdown_pct(bh["equity"])),
        "total_commission": rnd(bh["commission"]),
    }


# ---------------------------------------------------------------------------
# Strategy entry point
# ---------------------------------------------------------------------------


def compute_randomized_investment_simulation(ctx: Set3Context) -> dict:
    params: RandomizedSimulationParams = ctx.params or RandomizedSimulationParams()
    warnings: list[str] = []

    frame = slice_dates(ctx.prices, params.start_date, params.end_date)
    n_days = len(frame)
    if n_days < MIN_TRADING_DAYS:
        raise Set3StrategyUnavailable(
            f"Only {n_days} trading day(s) of {ctx.symbol} history in the selected "
            f"window; at least {MIN_TRADING_DAYS} are required."
        )

    if params.start_date and frame.index[0].date() > params.start_date:
        warnings.append(
            f"Requested start_date {params.start_date} is before the first available "
            f"price; simulation starts on {frame.index[0].date()}."
        )
    if params.end_date and frame.index[-1].date() < params.end_date:
        warnings.append(
            f"Requested end_date {params.end_date} is after the last available "
            f"price; simulation ends on {frame.index[-1].date()}."
        )

    dates = frame.index
    prices = frame["price"].to_numpy(dtype=float)
    start_d, end_d = dates[0].date(), dates[-1].date()
    years = years_between(start_d, end_d)
    if years < 1.0:
        warnings.append(
            "Window is shorter than one year: annualised figures extrapolate a short "
            "period and are not meaningful."
        )

    capital = float(params.initial_capital)
    rate = params.commission_percent / 100.0
    flat = float(params.commission_per_trade)
    seed_supplied = params.seed is not None
    seed_used = params.seed if seed_supplied else secrets.randbits(31)

    sim = simulate_random_portfolios(
        prices,
        initial_capital=capital,
        buy_probability=params.buy_probability,
        sell_probability=params.sell_probability,
        max_purchase_fraction=params.max_purchase_allocation_percent / 100.0,
        max_sell_fraction=params.max_sell_percent / 100.0,
        iterations=params.iterations,
        seed=seed_used,
        commission_rate=rate,
        commission_flat=flat,
    )
    equity = sim["equity"]

    # ---- Buy & Hold of the same asset, same window / capital / costs
    bh = buy_and_hold(prices, initial_capital=capital, commission_rate=rate, commission_flat=flat)
    bh_result = _bh_result(ctx.symbol, bh, capital, years)
    bh_return = bh["equity"][-1] / capital - 1.0

    # ---- Benchmark Buy & Hold, aligned to the simulation dates (as-of / ffill,
    #      so a benchmark value never comes from a later date)
    bench_equity = None
    bench_result = None
    bench_return = None
    bench_symbol = params.benchmark_symbol
    bench_frame = ctx.extra_prices.get(bench_symbol)
    if bench_symbol == ctx.symbol:
        bench_equity, bench_result, bench_return = bh["equity"], bh_result, bh_return
    elif bench_frame is None or bench_frame.empty:
        warnings.append(f"Benchmark {bench_symbol} has no stored price history; benchmark omitted.")
    else:
        aligned = bench_frame["price"].reindex(dates.union(bench_frame.index)).ffill().reindex(dates)
        if aligned.isna().any():
            warnings.append(
                f"Benchmark {bench_symbol} history starts after {start_d}; benchmark omitted."
            )
        else:
            b = buy_and_hold(
                aligned.to_numpy(dtype=float),
                initial_capital=capital,
                commission_rate=rate,
                commission_flat=flat,
            )
            bench_equity = b["equity"]
            bench_result = _bh_result(bench_symbol, b, capital, years)
            bench_return = bench_equity[-1] / capital - 1.0

    # ---- per-iteration results
    final = equity[:, -1]
    total_ret = final / capital - 1.0
    ann = annualized_return_pct(total_ret, years)
    mdd = max_drawdown_pct(equity)
    diff_bh = (total_ret - bh_return) * 100.0
    beat_bh = total_ret > bh_return
    beat_bench = None if bench_return is None else total_ret > bench_return

    iteration_results = []
    for i in range(params.iterations):
        iteration_results.append(
            {
                "iteration": i + 1,
                "final_value": rnd(final[i]),
                "final_cash": rnd(sim["cash"][i]),
                "final_shares": int(sim["shares"][i]),
                "total_return_percent": rnd(total_ret[i] * 100),
                "annualized_return_percent": None if ann is None else rnd(ann[i]),
                "max_drawdown_percent": rnd(mdd[i]),
                "buy_trades": int(sim["buys"][i]),
                "sell_trades": int(sim["sells"][i]),
                "total_commission": rnd(sim["commission"][i]),
                "difference_vs_buy_and_hold_points": rnd(diff_bh[i]),
                "beat_buy_and_hold": bool(beat_bh[i]),
                "beat_benchmark": None if beat_bench is None else bool(beat_bench[i]),
            }
        )

    # ---- aggregate statistics across iterations
    n = params.iterations
    aggregate = {
        "iterations": n,
        "initial_capital": rnd(capital),
        "average_final_value": rnd(final.mean()),
        "median_final_value": rnd(np.median(final)),
        "average_return_percent": rnd(total_ret.mean() * 100),
        "median_return_percent": rnd(np.median(total_ret) * 100),
        "best_return_percent": rnd(total_ret.max() * 100),
        "worst_return_percent": rnd(total_ret.min() * 100),
        "std_dev_return_percent": rnd(total_ret.std(ddof=1) * 100 if n > 1 else 0.0),
        "average_annualized_return_percent": None if ann is None else rnd(ann.mean()),
        "median_annualized_return_percent": None if ann is None else rnd(np.median(ann)),
        "average_max_drawdown_percent": rnd(mdd.mean()),
        "median_max_drawdown_percent": rnd(np.median(mdd)),
        "worst_max_drawdown_percent": rnd(mdd.min()),
        "average_trades": rnd((sim["buys"] + sim["sells"]).mean()),
        "percent_outperforming_buy_and_hold": rnd(beat_bh.mean() * 100),
        "percent_outperforming_benchmark": None if beat_bench is None else rnd(beat_bench.mean() * 100),
        "average_difference_vs_buy_and_hold_points": rnd(diff_bh.mean()),
        "median_difference_vs_buy_and_hold_points": rnd(np.median(diff_bh)),
        "average_difference_vs_benchmark_points": (
            None if bench_return is None else rnd((total_ret.mean() - bench_return) * 100)
        ),
    }

    # ---- chart data (portfolio value over time), downsampled for the frontend
    best_i = int(np.argmax(final))
    worst_i = int(np.argmin(final))
    median_i = int(np.argsort(final)[(n - 1) // 2])
    mean_path = equity.mean(axis=0)
    median_path = np.median(equity, axis=0)
    p5 = np.percentile(equity, 5, axis=0)
    p95 = np.percentile(equity, 95, axis=0)
    chart = []
    for t in downsample_indices(n_days, params.chart_max_points):
        chart.append(
            {
                "date": dates[t].date().isoformat(),
                "buy_and_hold": rnd(bh["equity"][t]),
                "benchmark": None if bench_equity is None else rnd(bench_equity[t]),
                "mean": rnd(mean_path[t]),
                "median": rnd(median_path[t]),
                "p5": rnd(p5[t]),
                "p95": rnd(p95[t]),
                "best_iteration": rnd(equity[best_i, t]),
                "worst_iteration": rnd(equity[worst_i, t]),
                "median_iteration": rnd(equity[median_i, t]),
            }
        )

    notes = [
        "Experimental stochastic simulation for research / education. Random trading "
        "is not a recommended or guaranteed investment strategy, and past simulated "
        "results do not predict future returns.",
        "Inspired by the Antifragility discussion of randomness; this experiment does "
        "not prove or disprove that theory.",
        f"Prices: {PRICE_BASIS}. Execution: {EXECUTION_ASSUMPTION}.",
        "Whole shares only; no leverage or shorting; cash and holdings can never go negative.",
        "Commission (percent + flat) applies to every executed trade, including Buy & Hold's entry.",
        "Idle cash earns no interest; everything is marked to market on the last day (no liquidation).",
        "Each iteration uses an independent random stream derived from one seed.",
        "'aggregate' summarises all iterations; 'iterationResults' are the individual runs.",
    ]
    if not seed_supplied:
        warnings.append(
            f"No seed supplied: results are not reproducible by default. "
            f"Re-send with seed={seed_used} to reproduce this exact run."
        )

    return to_jsonable(
        {
            "name": STRATEGY_NAME,
            "category": "quantitative",
            "symbol": ctx.symbol,
            "parameters": {
                "initial_capital": rnd(capital),
                "buy_probability": params.buy_probability,
                "sell_probability": params.sell_probability,
                "hold_probability": rnd(max(0.0, 1.0 - params.buy_probability - params.sell_probability), 6),
                "max_purchase_allocation_percent": params.max_purchase_allocation_percent,
                "max_sell_percent": params.max_sell_percent,
                "iterations": n,
                "seed_used": int(seed_used),
                "seed_supplied": seed_supplied,
                "reproducible": seed_supplied,
                "benchmark_symbol": bench_symbol,
                "commission_percent": params.commission_percent,
                "commission_per_trade": flat,
                "price_basis": PRICE_BASIS,
                "execution_assumption": EXECUTION_ASSUMPTION,
            },
            "period": {
                "start_date": start_d,
                "end_date": end_d,
                "trading_days": n_days,
                "years": rnd(years, 3),
            },
            "buy_and_hold": bh_result,
            "benchmark": bench_result,
            "aggregate": aggregate,
            "iteration_results": iteration_results,
            "sample_paths": {
                "best_iteration": best_i + 1,
                "worst_iteration": worst_i + 1,
                "median_iteration": median_i + 1,
            },
            "chart_data": chart,
            "warnings": warnings,
            "notes": notes,
        }
    )


def _required_symbols(params: RandomizedSimulationParams | None) -> tuple[str, ...]:
    return ((params or RandomizedSimulationParams()).benchmark_symbol,)


def _cacheable(params: RandomizedSimulationParams | None) -> bool:
    # Without a seed every call must produce a fresh random draw.
    return params is not None and params.seed is not None


# ---------------------------------------------------------------------------
# Strategy 2: Bayesian Return & Risk Model
# ---------------------------------------------------------------------------
# Source: article applying Bayesian probabilistic modelling to an Opening Range
# Breakout (ORB) setup (gap, relative volume, posterior predictive returns,
# Kelly sizing).
#
# CLASSIFICATION: a QUANTITATIVE MODEL, not a trading strategy. It estimates the
# probability distribution of a future return (and its risk) given a setup. It
# emits no buy / sell / hold instruction.
#
# ORB vs Bayesian: ORB is the TECHNICAL SETUP (needs intraday opening-range
# bars). Bayesian modelling is the STATISTICAL ENGINE that evaluates outcomes
# conditioned on a setup. They are not the same thing. The backend stores DAILY
# bars only, so ORB itself cannot be built; this model conditions on a
# daily-bar proxy setup (opening gap + relative volume) that is observable at the
# close of day t, and models the return over the next ``horizon_days`` closes.
#
# Model (all closed-form, no sampling noise in the main results):
#   x_i | mu, s2 ~ Normal(mu, s2)           i.i.d. outcome per setup (non-overlapping)
#   s2 ~ Inverse-Gamma(nu0/2, nu0*sigma0^2/2),   mu | s2 ~ Normal(mu0, s2/kappa0)
# Posterior: kappa_n = kappa0 + n, nu_n = nu0 + n,
#   mu_n = (kappa0*mu0 + n*xbar)/kappa_n,
#   nu_n*sigma_n^2 = nu0*sigma0^2 + sum (x-xbar)^2 + kappa0*n/kappa_n*(xbar-mu0)^2
# mu | data ~ Student-t(nu_n, mu_n, sigma_n^2/kappa_n);
# posterior predictive of a NEW outcome ~ Student-t(nu_n, mu_n, sigma_n^2(1+1/kappa_n)).
# sigma0 (prior scale) is taken from the all-days baseline sample (empirical
# Bayes); mu0 defaults to 0 (no edge a priori). Monte Carlo (seeded, so exactly
# reproducible) is used ONLY for the setup-vs-baseline comparison and for the
# Kelly-fraction uncertainty.
# ---------------------------------------------------------------------------

BAYES_ID = "bayesian_return_risk_model"
BAYES_NAME = "Bayesian Return and Risk Model"
BAYES_VERSION = "1.0.0"
BAYES_MIN_BASELINE_OBS = 30
BAYES_MIN_POSTERIOR_OBS = 3
BAYES_MAX_ABS_GAP = 0.5  # |gap| beyond 50 % = data error / unadjusted split, ignored
BAYES_GRID_POINTS = 121
BAYES_HIST_BINS = 40


def _sample_stats(x: np.ndarray) -> dict:
    n = int(len(x))
    out: dict = {"observations": n}
    if n == 0:
        return out
    mean = float(x.mean())
    std = float(x.std(ddof=1)) if n > 1 else None
    out.update(
        mean_pct=rnd(mean, 4),
        std_pct=rnd(std, 4) if std is not None else None,
        median_pct=rnd(np.median(x), 4),
        min_pct=rnd(x.min(), 4),
        max_pct=rnd(x.max(), 4),
        positive_share_pct=rnd((x > 0).mean() * 100.0, 2),
    )
    if n > 3 and std:
        z = (x - mean) / float(x.std(ddof=0))
        out["skewness"] = rnd((z**3).mean(), 3)
        out["excess_kurtosis"] = rnd((z**4).mean() - 3.0, 3)
    if n >= 20:
        q05 = float(np.percentile(x, 5))
        tail = x[x <= q05]
        out["empirical_var95_pct"] = rnd(-q05, 4)
        out["empirical_es95_pct"] = rnd(-float(tail.mean()), 4)
    return out


def _nig_posterior(x: np.ndarray, mu0: float, kappa0: float, nu0: float, sigma0: float) -> dict:
    """Normal-Inverse-Gamma conjugate update (values in % units)."""
    n = len(x)
    xbar = float(x.mean())
    ss = float(((x - xbar) ** 2).sum())
    kn = kappa0 + n
    mun = (kappa0 * mu0 + n * xbar) / kn
    nun = nu0 + n
    sn2 = (nu0 * sigma0**2 + ss + kappa0 * n / kn * (xbar - mu0) ** 2) / nun
    return {"n": n, "kn": kn, "mun": mun, "nun": nun, "sn2": sn2}


def _posterior_blocks(post: dict, loss_threshold: float) -> tuple[dict, dict]:
    kn, mun, nun, sn2 = post["kn"], post["mun"], post["nun"], post["sn2"]
    mean_scale = math.sqrt(sn2 / kn)
    pred_scale = math.sqrt(sn2 * (1.0 + 1.0 / kn))
    q = {p_: student_t_ppf(p_, nun) for p_ in (0.05, 0.25, 0.5, 0.75, 0.95)}
    posterior = {
        "mean_pct": rnd(mun, 4),
        "mean_lower90_pct": rnd(mun + mean_scale * q[0.05], 4),
        "mean_upper90_pct": rnd(mun + mean_scale * q[0.95], 4),
        "prob_mean_positive": rnd(student_t_cdf(mun / mean_scale, nun), 4),
        "sigma_pct": rnd(math.sqrt(nun * sn2 / (nun - 2.0)), 4),
        "kappa_n": rnd(kn, 3),
        "dof_nu_n": rnd(nun, 3),
    }
    predictive = {
        "location_pct": rnd(mun, 4),
        "scale_pct": rnd(pred_scale, 4),
        "dof": rnd(nun, 3),
        "mean_pct": rnd(mun, 4),
        "std_pct": rnd(pred_scale * math.sqrt(nun / (nun - 2.0)), 4),
        "p05_pct": rnd(mun + pred_scale * q[0.05], 4),
        "p25_pct": rnd(mun + pred_scale * q[0.25], 4),
        "p50_pct": rnd(mun, 4),
        "p75_pct": rnd(mun + pred_scale * q[0.75], 4),
        "p95_pct": rnd(mun + pred_scale * q[0.95], 4),
        "prob_gain": rnd(student_t_cdf(mun / pred_scale, nun), 4),
        "prob_loss": rnd(student_t_cdf(-mun / pred_scale, nun), 4),
        "loss_threshold_pct": loss_threshold,
        "prob_loss_beyond_threshold": rnd(
            student_t_cdf((-loss_threshold - mun) / pred_scale, nun), 4
        ),
        "var95_pct": rnd(-(mun + pred_scale * q[0.05]), 4),
        "es95_pct": rnd(-(mun + pred_scale * student_t_lower_tail_mean(0.05, nun)), 4),
    }
    return posterior, predictive


def _mean_draws(post: dict, rng: np.random.Generator, n: int) -> np.ndarray:
    return post["mun"] + math.sqrt(post["sn2"] / post["kn"]) * rng.standard_t(post["nun"], size=n)


def _select_non_overlapping(idx: np.ndarray, horizon: int) -> np.ndarray:
    """Greedy: keep an event only if its forward window starts after the
    previous kept event's window ended (independent outcomes)."""
    keep: list[int] = []
    last = -(10**12)
    for i in idx:
        if i >= last + horizon:
            keep.append(int(i))
            last = int(i)
    return np.asarray(keep, dtype=int)


def _t_pdf_grid(x: np.ndarray, loc: float, scale: float, df: float) -> np.ndarray:
    return np.array([student_t_pdf((v - loc) / scale, df) / scale for v in x])


def compute_bayesian_return_risk_model(ctx: Set3Context) -> dict:
    p: BayesianParams = ctx.params or BayesianParams()
    frame = ctx.prices
    if p.lookback_days is not None and len(frame):
        frame = frame[frame.index >= frame.index[-1] - pd.Timedelta(days=p.lookback_days)]
    n = len(frame)
    h, L = p.horizon_days, p.volume_lookback
    min_bars = L + 1 + h * BAYES_MIN_BASELINE_OBS
    if n < min_bars:
        raise Set3StrategyUnavailable(
            f"Only {n} price bar(s) of {ctx.symbol} are available in the selected window; "
            f"at least {min_bars} are needed for a {h}-day horizon "
            f"(>= {BAYES_MIN_BASELINE_OBS} independent baseline outcomes)."
        )

    price = frame["price"].to_numpy(dtype=float)
    dates = frame.index
    warnings: list[str] = []

    # forward outcome (in %), measured from the close of day t
    fwd = np.full(n, np.nan)
    fwd[: n - h] = (price[h:] / price[:-h] - 1.0) * 100.0

    # ---- setup variables (all observable at the close of day t) --------------
    raw_open = frame["open"].to_numpy(dtype=float) if "open" in frame else np.full(n, np.nan)
    raw_close = frame["close"].to_numpy(dtype=float)
    volume = pd.Series(frame["volume"].to_numpy(dtype=float)).where(lambda s: s > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.full(n, np.nan)
        gap[1:] = raw_open[1:] / raw_close[:-1] - 1.0
        bad_gap = np.isfinite(gap) & (np.abs(gap) > BAYES_MAX_ABS_GAP)
        if bad_gap.any():
            warnings.append(
                f"{int(bad_gap.sum())} bar(s) with an opening gap beyond ±{BAYES_MAX_ABS_GAP:.0%} "
                "were ignored as probable data errors / unadjusted splits."
            )
        gap = np.where(bad_gap, np.nan, gap)
        avg_vol = volume.rolling(L, min_periods=L).mean().shift(1).to_numpy()
        relvol = volume.to_numpy() / avg_vol
        relvol = np.where(np.isfinite(relvol), relvol, np.nan)

    g = p.gap_min_pct / 100.0
    with np.errstate(invalid="ignore"):
        if p.setup_direction == "up":
            gap_ok = gap >= g
        elif p.setup_direction == "down":
            gap_ok = gap <= -g
        else:
            gap_ok = np.abs(gap) >= g
        setup = gap_ok & (relvol >= p.min_relative_volume)
    eligible = np.arange(L, n)  # bars with a full volume look-back and a previous close
    have_setup_data = int((np.isfinite(gap[eligible]) & np.isfinite(relvol[eligible])).sum())
    setup_data_ok = have_setup_data >= 0.5 * len(eligible)

    # ---- outcome samples -------------------------------------------------------
    valid_fwd = eligible[np.isfinite(fwd[eligible])]
    base_idx = valid_fwd[::h]  # non-overlapping blocks
    base_x = fwd[base_idx]
    cond_idx = _select_non_overlapping(valid_fwd[setup[valid_fwd]], h)
    cond_x = fwd[cond_idx]

    base_sample = _sample_stats(base_x)
    sigma0 = float(base_x.std(ddof=1))
    if not np.isfinite(sigma0) or sigma0 <= 0:
        raise Set3StrategyUnavailable(
            f"{ctx.symbol} has no variation in {h}-day returns over the selected window."
        )
    mu0, kappa0, nu0 = p.prior_mean_pct, p.prior_strength, p.prior_dof
    prior = {
        "mean_pct": mu0,
        "strength_kappa0": kappa0,
        "dof_nu0": nu0,
        "scale_sigma0_pct": rnd(sigma0, 4),
        "scale_source": (
            f"Empirical Bayes: sample standard deviation of {len(base_x)} "
            f"non-overlapping {h}-day returns of all days"
        ),
    }

    base_post = _nig_posterior(base_x, mu0, kappa0, nu0, sigma0)
    b_posterior, b_predictive = _posterior_blocks(base_post, p.loss_threshold_pct)
    baseline = {
        "label": f"All days (unconditional) - {h}-day return",
        "sample": base_sample,
        "prior": prior,
        "posterior": b_posterior,
        "predictive": b_predictive,
        "sample_adequate": len(base_x) >= BAYES_MIN_BASELINE_OBS,
        "note": None,
    }

    cond_block = None
    comparison = None
    cond_post = None
    status = "ok"
    if not setup_data_ok:
        status = "partial"
        warnings.append(
            "Opening-gap and/or volume data are missing for most bars, so the setup could not be "
            "evaluated; only the unconditional (all-days) distribution is returned."
        )
    else:
        cond_sample = _sample_stats(cond_x)
        adequate = len(cond_x) >= p.min_setup_observations
        note = None
        posterior = predictive = None
        if len(cond_x) >= BAYES_MIN_POSTERIOR_OBS:
            cond_post = _nig_posterior(cond_x, mu0, kappa0, nu0, sigma0)
            posterior, predictive = _posterior_blocks(cond_post, p.loss_threshold_pct)
            if not adequate:
                note = (
                    f"Only {len(cond_x)} independent setup outcome(s) (< {p.min_setup_observations}): "
                    "the posterior is dominated by the prior and the intervals are wide; "
                    "Kelly sizing is withheld."
                )
        else:
            status = "partial"
            note = (
                f"Only {len(cond_x)} independent setup outcome(s) found (< {BAYES_MIN_POSTERIOR_OBS}); "
                "no posterior can be reported for the setup."
            )
        if note:
            warnings.append(note)
        cond_block = {
            "label": f"After setup - {h}-day return",
            "sample": cond_sample,
            "prior": prior,
            "posterior": posterior,
            "predictive": predictive,
            "sample_adequate": adequate,
            "note": note,
        }

    # ---- seeded Monte-Carlo: comparison + Kelly uncertainty --------------------
    rng = np.random.default_rng(p.seed)
    kelly = {
        "applicable": False,
        "reason": None,
        "formula": "f* = mu / sigma^2 (continuous-time Kelly for a Gaussian return; mu, sigma^2 per holding period)",
        "full_kelly_fraction": None,
        "posterior_p05": None,
        "posterior_p50": None,
        "posterior_p95": None,
        "prob_positive_edge": None,
        "fraction_multiplier": p.kelly_fraction_multiplier,
        "cap": p.kelly_cap,
        "uncertainty_adjusted_fraction": None,
        "safeguards": [
            "Analytical metric only - it is not an order size or an instruction to trade.",
            "Reported only when the setup sample is adequate and the posterior mean return is positive.",
            "The adjusted figure uses the posterior 5th percentile of f* (not the point estimate), "
            f"scaled by {p.kelly_fraction_multiplier:g} and capped at {p.kelly_cap:g} (no leverage).",
            "Full Kelly is shown uncapped for analysis; values above 1 imply leverage.",
            "Assumes i.i.d. Gaussian outcomes and ignores costs; it is highly sensitive to estimation error.",
        ],
    }
    if cond_post is None:
        kelly["reason"] = "No posterior for the setup (too few independent setup outcomes)."
    elif not cond_block["sample_adequate"]:
        kelly["reason"] = (
            f"Setup sample ({len(cond_x)}) is below the minimum of {p.min_setup_observations}."
        )
    elif cond_post["mun"] <= 0:
        kelly["reason"] = "Posterior mean return is not positive: no positive-edge sizing exists."
    else:
        k = p.n_draws
        tau = rng.gamma(shape=cond_post["nun"] / 2.0, scale=2.0 / (cond_post["nun"] * cond_post["sn2"]), size=k)
        s2 = 1.0 / tau
        mu = cond_post["mun"] + np.sqrt(s2 / cond_post["kn"]) * rng.standard_normal(k)
        f_draws = 100.0 * mu / s2  # % units -> fractions: (mu/100)/(s2/1e4)
        e_s2 = cond_post["nun"] * cond_post["sn2"] / (cond_post["nun"] - 2.0)
        p05 = float(np.percentile(f_draws, 5))
        adj = min(p.kelly_cap, p.kelly_fraction_multiplier * max(p05, 0.0))
        kelly.update(
            applicable=True,
            full_kelly_fraction=rnd(100.0 * cond_post["mun"] / e_s2, 4),
            posterior_p05=rnd(p05, 4),
            posterior_p50=rnd(np.percentile(f_draws, 50), 4),
            posterior_p95=rnd(np.percentile(f_draws, 95), 4),
            prob_positive_edge=cond_block["posterior"]["prob_mean_positive"],
            uncertainty_adjusted_fraction=rnd(adj, 4),
        )

    if cond_post is not None:
        k = p.n_draws
        diff = _mean_draws(cond_post, rng, k) - _mean_draws(base_post, rng, k)
        comparison = {
            "prob_setup_mean_exceeds_baseline": rnd(float((diff > 0).mean()), 4),
            "mean_difference_median_pct": rnd(np.percentile(diff, 50), 4),
            "mean_difference_lower90_pct": rnd(np.percentile(diff, 5), 4),
            "mean_difference_upper90_pct": rnd(np.percentile(diff, 95), 4),
            "method": (
                f"{k} seeded posterior draws of each mean (independent); the baseline contains "
                "the setup days, so it is the unconditional reference, not a 'no-setup' sample"
            ),
        }

    # ---- chart series ------------------------------------------------------------
    pred_sets = [("baseline", b_predictive)]
    if cond_post is not None:
        pred_sets.append(("setup", cond_block["predictive"]))
    lo = min(
        s["location_pct"] + s["scale_pct"] * student_t_ppf(0.001, s["dof"]) for _, s in pred_sets
    )
    hi = max(
        s["location_pct"] + s["scale_pct"] * student_t_ppf(0.999, s["dof"]) for _, s in pred_sets
    )
    xs = np.linspace(lo, hi, BAYES_GRID_POINTS)
    pdf_b = _t_pdf_grid(xs, b_predictive["location_pct"], b_predictive["scale_pct"], b_predictive["dof"])
    pdf_s = (
        _t_pdf_grid(xs, cond_block["predictive"]["location_pct"], cond_block["predictive"]["scale_pct"],
                    cond_block["predictive"]["dof"])
        if cond_post is not None else None
    )
    pred_chart = [
        {"x": rnd(xs[i], 4), "setup": rnd(pdf_s[i], 6) if pdf_s is not None else None,
         "baseline": rnd(pdf_b[i], 6)}
        for i in range(len(xs))
    ]

    def _mean_pdf(post: dict) -> tuple[float, float, float, float]:
        sc = math.sqrt(post["sn2"] / post["kn"])
        return post["mun"], sc, post["nun"], 0.0

    mp = [("baseline", _mean_pdf(base_post))]
    if cond_post is not None:
        mp.append(("setup", _mean_pdf(cond_post)))
    mlo = min(m + s * student_t_ppf(0.001, d) for _, (m, s, d, _) in mp)
    mhi = max(m + s * student_t_ppf(0.999, d) for _, (m, s, d, _) in mp)
    mx = np.linspace(mlo, mhi, BAYES_GRID_POINTS)
    mpb = _t_pdf_grid(mx, *mp[0][1][:3])
    mps = _t_pdf_grid(mx, *mp[1][1][:3]) if cond_post is not None else None
    mean_chart = [
        {"x": rnd(mx[i], 4), "setup": rnd(mps[i], 6) if mps is not None else None,
         "baseline": rnd(mpb[i], 6)}
        for i in range(len(mx))
    ]

    edges = np.linspace(lo, hi, BAYES_HIST_BINS + 1)
    width = edges[1] - edges[0]
    cb = np.histogram(base_x, bins=edges)[0] / (len(base_x) * width)
    cs_ = np.histogram(cond_x, bins=edges)[0] / (len(cond_x) * width) if cond_block and len(cond_x) else None
    hist = [
        {"x_start": rnd(edges[i], 4), "x_end": rnd(edges[i + 1], 4),
         "setup_density": rnd(cs_[i], 6) if cs_ is not None else None,
         "baseline_density": rnd(cb[i], 6)}
        for i in range(BAYES_HIST_BINS)
    ]

    events = [
        {
            "date": dates[i].date().isoformat(),
            "gap_pct": rnd(gap[i] * 100.0, 3),
            "relative_volume": rnd(relvol[i], 3),
            "forward_return_pct": rnd(fwd[i], 4),
        }
        for i in cond_idx[-p.max_events:]
    ] if p.max_events else []

    last = n - 1
    if setup_data_ok and np.isfinite(gap[last]) and np.isfinite(relvol[last]):
        current = {
            "date": dates[last].date().isoformat(),
            "gap_pct": rnd(gap[last] * 100.0, 3),
            "relative_volume": rnd(relvol[last], 3),
            "setup_active": bool(setup[last]),
            "note": "Evaluated at the latest close; the outcome window (next "
                    f"{h} trading day(s)) has not happened yet.",
        }
    else:
        current = {
            "date": dates[last].date().isoformat(),
            "gap_pct": None, "relative_volume": None, "setup_active": None,
            "note": "Opening gap or relative volume is unavailable for the latest bar.",
        }

    # ---- explanation -------------------------------------------------------------
    direction_txt = {"up": "gap-up", "down": "gap-down", "any": "gap"}[p.setup_direction]
    if cond_block and cond_block["posterior"]:
        cp = cond_block["posterior"]
        summary_txt = (
            f"After {len(cond_x)} independent {direction_txt} (>= {p.gap_min_pct:g}%) / "
            f"high-volume (>= {p.min_relative_volume:g}x) setups, the posterior mean {h}-day return is "
            f"{cp['mean_pct']:.3f}% (90% credible interval {cp['mean_lower90_pct']:.3f}% to "
            f"{cp['mean_upper90_pct']:.3f}%); P(mean > 0) = {cp['prob_mean_positive']:.0%}. "
            f"The all-days baseline posterior mean is {b_posterior['mean_pct']:.3f}%."
        )
        classification = "setup_sample_adequate" if cond_block["sample_adequate"] else "setup_sample_insufficient"
    else:
        summary_txt = (
            f"All-days posterior mean {h}-day return is {b_posterior['mean_pct']:.3f}% "
            f"(90% credible interval {b_posterior['mean_lower90_pct']:.3f}% to "
            f"{b_posterior['mean_upper90_pct']:.3f}%). The setup distribution is unavailable."
        )
        classification = "setup_unavailable"
    points = [
        f"Baseline predictive {h}-day return: 5th-95th percentile {b_predictive['p05_pct']:.2f}% to "
        f"{b_predictive['p95_pct']:.2f}%; 95% VaR {b_predictive['var95_pct']:.2f}%, expected shortfall "
        f"{b_predictive['es95_pct']:.2f}%.",
    ]
    if comparison:
        points.append(
            f"P(setup mean > baseline mean) = {comparison['prob_setup_mean_exceeds_baseline']:.0%} "
            f"(difference median {comparison['mean_difference_median_pct']:.3f}%)."
        )
    if kelly["applicable"]:
        points.append(
            f"Uncertainty-adjusted Kelly fraction (analytical, capped): {kelly['uncertainty_adjusted_fraction']:.2f}."
        )
    elif kelly["reason"]:
        points.append(f"Kelly metric withheld: {kelly['reason']}")

    if baseline["sample"].get("excess_kurtosis") is not None and baseline["sample"]["excess_kurtosis"] > 1.0:
        warnings.append(
            f"Baseline returns are fat-tailed (excess kurtosis {baseline['sample']['excess_kurtosis']}); "
            "the Normal-based predictive tails can understate extreme moves - compare with the "
            "empirical VaR / expected shortfall in the sample blocks."
        )

    return to_jsonable(
        {
            "strategy_id": BAYES_ID,
            "name": BAYES_NAME,
            "subcategory": "Bayesian Return & Risk Modelling",
            "symbol": ctx.symbol,
            "description": (
                "Bayesian (Normal-Inverse-Gamma) model of the return that follows a daily-bar "
                "gap + relative-volume setup. Returns the posterior of the mean return, the "
                "posterior predictive return distribution, probability and downside-risk "
                "metrics (VaR / expected shortfall), a comparison with all days and an analytical "
                "Kelly-fraction metric. A model of outcomes, not a trading signal."
            ),
            "calculation_version": BAYES_VERSION,
            "calculation_status": status,
            "parameters": {
                "horizon_days": h,
                "setup_direction": p.setup_direction,
                "gap_min_pct": p.gap_min_pct,
                "min_relative_volume": p.min_relative_volume,
                "volume_lookback": L,
                "min_setup_observations": p.min_setup_observations,
                "lookback_days": p.lookback_days,
                "prior_mean_pct": mu0,
                "prior_strength": kappa0,
                "prior_dof": nu0,
                "loss_threshold_pct": p.loss_threshold_pct,
                "kelly_fraction_multiplier": p.kelly_fraction_multiplier,
                "kelly_cap": p.kelly_cap,
                "seed": p.seed,
                "n_draws": p.n_draws,
                "reproducible": True,
                "price_basis": "adjusted_close (outcomes); raw open / close (gap)",
                "monte_carlo_used_for": ["setup-vs-baseline comparison", "Kelly fraction uncertainty"],
            },
            "setup": {
                "direction": p.setup_direction,
                "gap_min_pct": p.gap_min_pct,
                "min_relative_volume": p.min_relative_volume,
                "volume_lookback": L,
                "horizon_days": h,
                "condition": (
                    f"open / previous close - 1 {'>=' if p.setup_direction == 'up' else '<=' if p.setup_direction == 'down' else '|.| >='} "
                    f"{'-' if p.setup_direction == 'down' else ''}{p.gap_min_pct:g}% AND volume >= "
                    f"{p.min_relative_volume:g} x average volume of the previous {L} days"
                ),
                "entry_timing": "Observed at the close of day t (gap and day-t volume are both known then); no look-ahead.",
                "outcome_definition": f"Adjusted-close return from the close of day t to the close of day t+{h}, in %.",
                "sampling": (
                    "Non-overlapping outcomes" if h > 1 else "One outcome per day"
                ) + " so observations are independent as the model assumes.",
            },
            "period": {
                "start_date": dates[0].date().isoformat(),
                "end_date": dates[-1].date().isoformat(),
                "bars": n,
            },
            "current": current,
            "baseline": baseline,
            "conditional": cond_block,
            "comparison": comparison,
            "kelly": kelly,
            "predictive_pdf_chart": pred_chart,
            "mean_posterior_pdf_chart": mean_chart,
            "empirical_histogram": hist,
            "recent_events": events,
            "interpretation": {"summary": summary_txt, "points": points, "classification": classification},
            "assumptions": [
                f"Outcome = {h}-day adjusted-close return after the close on which the setup is observed.",
                "Outcomes are i.i.d. Normal with unknown mean and variance (conjugate Normal-Inverse-Gamma "
                "prior). Real returns have fat tails and volatility clustering - see the sample "
                "skewness / kurtosis and empirical VaR / ES for a model check.",
                f"Prior: mean {mu0:g}% (no edge a priori), strength {kappa0:g} pseudo-observation(s), "
                f"{nu0:g} degrees of freedom, scale from the all-days sample (empirical Bayes). "
                "Prior parameters are inputs, not results.",
                "Setup thresholds (gap, relative volume, look-back) are user inputs and are not optimised.",
                "All risk metrics refer to a LONG position held for the horizon; no shorting, costs or slippage.",
            ],
            "limitations": [
                "Opening Range Breakout (ORB) needs intraday bars to define the opening range; the "
                "backend stores daily OHLCV only, so ORB itself is NOT implemented. The setup here is a "
                "daily-bar proxy (opening gap + relative volume) and is not equivalent to ORB.",
                "The setup sample is often small; with few observations the posterior is dominated by "
                "the prior (see sampleAdequate and the warnings).",
                "Gap uses the raw open versus the previous raw close; ex-dividend days can create small "
                "artificial gaps.",
                "Kelly output is analytical only and is not an execution instruction.",
                "The source article analyses individual stocks; this endpoint applies the method to the "
                "ETFs served by the Set 3 ETF API.",
            ],
            "warnings": warnings,
            "notes": [
                "Main results are closed-form; only the comparison and the Kelly uncertainty use "
                f"Monte-Carlo draws, seeded with {p.seed} so results are exactly reproducible.",
                "Densities in the chart series are per 1 percentage point and are comparable across series.",
            ],
        }
    )


# ---------------------------------------------------------------------------
# Strategy 3: Statistical Control Chart Strategy
# ---------------------------------------------------------------------------
# Source: article applying statistical process control (SPC) control charts and
# the Nelson rules to price data. CLASSIFICATION: quantitative; it flags
# statistically unusual behaviour. It does not output buy / sell, because the
# article's rules say a process is "out of control", not which way to trade it
# (momentum vs mean reversion is a separate, unvalidated hypothesis).
#
# VALIDATION OF THE RULES (mathematical review, see ``ControlChartResult``):
# * Control limits use a TRAILING baseline that EXCLUDES the point being tested
#   (shift(1)); including it would shrink z and mask exactly the outliers we
#   want to detect.
# * A control chart assumes an i.i.d., roughly Normal, stationary series.
#   Price LEVELS are non-stationary (a random walk), so on levels the rules fire
#   in every trend - that is the "trend detection" of the article but it is not a
#   statistically calibrated false-alarm rate. The default series is therefore
#   RETURNS; ``series=price`` reproduces the moving-average chart with that caveat.
# * Returns are fat-tailed: rule 1 fires far more often than 0.27 %. Each rule's
#   observed rate is reported next to its nominal rate under an iid N(0,1)
#   process (seeded simulation using the very same rule code).
# * Rules implemented are the standard Nelson (1984) rules 1-7:
#     1  one point beyond 3 sigma
#     2  nine points in a row on the same side of the centre line
#     3  six points in a row steadily increasing or decreasing   (5 differences)
#     4  fourteen points in a row alternating up and down        (13 differences)
#     5  two of three points beyond 2 sigma on the same side
#     6  four of five points beyond 1 sigma on the same side
#     7  fifteen points in a row within 1 sigma of the centre line (either side)
#   Rules 5 and 6 fire only when the CURRENT point is itself beyond the zone, so
#   a pattern is reported when it completes, not one bar later.
# ---------------------------------------------------------------------------

SPC_ID = "statistical_control_chart_strategy"
SPC_NAME = "Statistical Control Chart Strategy"
SPC_VERSION = "1.0.0"
SPC_MIN_EVAL_BARS = 30
SPC_MR_D2 = 1.128  # E[range of 2 N(0,1)] - converts mean moving range to sigma
SPC_SIM_N = 200_000
SPC_SIM_SEED = 20_240_601

SPC_RULES: dict[int, dict[str, str]] = {
    1: {"name": "One point beyond 3 sigma",
        "definition": "A single point lies more than 3 standard deviations from the centre line.",
        "direction": "above / below the centre line"},
    2: {"name": "Nine points on one side",
        "definition": "Nine consecutive points are on the same side of the centre line.",
        "direction": "side of the centre line (persistent shift)"},
    3: {"name": "Six-point trend",
        "definition": "Six consecutive points are steadily increasing or steadily decreasing.",
        "direction": "up / down trend"},
    4: {"name": "Fourteen-point alternation",
        "definition": "Fourteen consecutive points alternate up and down.",
        "direction": "none (over-adjustment / oscillation)"},
    5: {"name": "Two of three beyond 2 sigma",
        "definition": "Two of three consecutive points are more than 2 standard deviations from the "
                      "centre line on the same side.",
        "direction": "above / below the centre line"},
    6: {"name": "Four of five beyond 1 sigma",
        "definition": "Four of five consecutive points are more than 1 standard deviation from the "
                      "centre line on the same side.",
        "direction": "above / below the centre line"},
    7: {"name": "Fifteen points within 1 sigma",
        "definition": "Fifteen consecutive points lie within 1 standard deviation of the centre line "
                      "(either side) - unusually low variability.",
        "direction": "none (reduced variability)"},
}


def _run_all(cond: np.ndarray, k: int) -> np.ndarray:
    """True at i when cond[i-k+1 .. i] are all True."""
    out = np.zeros(len(cond), dtype=bool)
    if len(cond) >= k:
        c = np.concatenate(([0], np.cumsum(cond.astype(np.int64))))
        out[k - 1:] = (c[k:] - c[:-k]) == k
    return out


def _count_in_window(cond: np.ndarray, k: int) -> np.ndarray:
    """Number of True values in cond[i-k+1 .. i] (0 until a full window exists)."""
    out = np.zeros(len(cond), dtype=np.int64)
    if len(cond) >= k:
        c = np.concatenate(([0], np.cumsum(cond.astype(np.int64))))
        out[k - 1:] = c[k:] - c[:-k]
    return out


def _spc_rule_flags(x: np.ndarray, z: np.ndarray) -> dict[int, dict[str, np.ndarray]]:
    """Evaluate Nelson rules 1-7. ``z`` is the standardised series (NaN where the
    baseline is not yet defined), ``x`` the raw charted values. Returns, per rule,
    boolean masks ``pos`` (above / increasing), ``neg`` (below / decreasing) and
    ``neutral`` (direction-free rules)."""
    n = len(z)
    valid = np.isfinite(z)
    with np.errstate(invalid="ignore"):
        up, dn = z > 0, z < 0
        z1p, z1n = z > 1, z < -1
        z2p, z2n = z > 2, z < -2
        z3p, z3n = z > 3, z < -3
        within1 = np.abs(z) < 1
    dx = np.zeros(n)
    dx[1:] = x[1:] - x[:-1]
    inc, dec = dx > 0, dx < 0
    inc[0] = dec[0] = False
    alt = np.zeros(n, dtype=bool)
    alt[2:] = (dx[2:] * dx[1:-1]) < 0
    empty = np.zeros(n, dtype=bool)
    return {
        1: {"pos": z3p, "neg": z3n, "neutral": empty},
        2: {"pos": _run_all(up, 9), "neg": _run_all(dn, 9), "neutral": empty},
        3: {"pos": _run_all(inc, 5) & _run_all(valid, 6),
            "neg": _run_all(dec, 5) & _run_all(valid, 6), "neutral": empty},
        4: {"pos": empty, "neg": empty, "neutral": _run_all(alt, 12) & _run_all(valid, 14)},
        5: {"pos": z2p & (_count_in_window(z2p, 3) >= 2),
            "neg": z2n & (_count_in_window(z2n, 3) >= 2), "neutral": empty},
        6: {"pos": z1p & (_count_in_window(z1p, 5) >= 4),
            "neg": z1n & (_count_in_window(z1n, 5) >= 4), "neutral": empty},
        7: {"pos": empty, "neg": empty, "neutral": _run_all(within1, 15)},
    }


@lru_cache(maxsize=1)
def _spc_nominal_rates() -> dict[int, float]:
    """Rule trigger rate (% of bars) for iid N(0,1) data with KNOWN centre / sigma.

    Computed with the same rule code on a seeded simulation, so it is exact in
    definition and reproducible. Estimating centre / sigma from a finite trailing
    window adds some extra false alarms on top of these figures.
    """
    z = np.random.default_rng(SPC_SIM_SEED).standard_normal(SPC_SIM_N)
    flags = _spc_rule_flags(z, z)
    return {
        r: float((f["pos"] | f["neg"] | f["neutral"]).mean() * 100.0) for r, f in flags.items()
    }


def _zone(z: float) -> str:
    side = "above" if z > 0 else "below"
    a = abs(z)
    if a > 3:
        return f"beyond_3_sigma_{side}"
    if a > 2:
        return f"2_to_3_sigma_{side}"
    if a > 1:
        return f"1_to_2_sigma_{side}"
    return "within_1_sigma"


def compute_statistical_control_chart_strategy(ctx: Set3Context) -> dict:
    p: ControlChartParams = ctx.params or ControlChartParams()
    enabled = [int(r) for r in p.rules.split(",")]
    price = ctx.prices["price"].astype(float)

    if p.series == "returns":
        x = compute_returns(price, p.return_type) * 100.0
        unit, label = "percent", f"{p.return_type} return (%)"
    else:
        x = price
        unit, label = "price", "adjusted close"
    if len(x) < p.window + SPC_MIN_EVAL_BARS:
        raise Set3StrategyUnavailable(
            f"Only {len(x)} observation(s) of {ctx.symbol} are available; a control chart with a "
            f"{p.window}-bar baseline needs at least {p.window + SPC_MIN_EVAL_BARS}."
        )

    # trailing baseline that EXCLUDES the point under test
    center = x.rolling(p.window).mean().shift(1)
    if p.sigma_method == "std":
        sigma = x.rolling(p.window).std(ddof=1).shift(1)
    else:
        sigma = (x.diff().abs().rolling(p.window - 1).mean() / SPC_MR_D2).shift(1)
    sigma = sigma.where(sigma > 0)
    z_s = (x - center) / sigma

    xv, zv = x.to_numpy(dtype=float), z_s.to_numpy(dtype=float)
    dates = x.index
    n = len(xv)
    valid = np.isfinite(zv)
    n_valid = int(valid.sum())
    if n_valid < SPC_MIN_EVAL_BARS:
        raise Set3StrategyUnavailable(
            f"Only {n_valid} bar(s) have a usable baseline (zero-variance windows are skipped)."
        )

    flags = _spc_rule_flags(xv, zv)
    nominal = _spc_nominal_rates()
    last = n - 1
    recent_start = max(0, n - p.recent_bars)

    rule_rows, events = [], []
    active_now: list[int] = []
    recent_rules: list[int] = []
    active_dirs: set[str] = set()
    trig_by_bar: dict[int, list[int]] = {}
    for r in range(1, 8):
        f = flags[r]
        trig = (f["pos"] | f["neg"] | f["neutral"]) if r in enabled else np.zeros(n, dtype=bool)
        prev = np.concatenate(([False], trig[:-1]))
        onset = np.flatnonzero(trig & ~prev)
        for i in np.flatnonzero(trig):
            trig_by_bar.setdefault(int(i), []).append(r)
        is_now, is_recent = bool(trig[last]), bool(trig[recent_start:].any())
        if is_now:
            active_now.append(r)
            if f["pos"][last]:
                active_dirs.add("pos")
            elif f["neg"][last]:
                active_dirs.add("neg")
            else:
                active_dirs.add("none")
        if is_recent:
            recent_rules.append(r)
        for i in onset:
            if f["pos"][i]:
                d = "up" if r == 3 else "above"
            elif f["neg"][i]:
                d = "down" if r == 3 else "below"
            else:
                d = "none"
            events.append(
                {"date": dates[i].date().isoformat(), "rule": r, "rule_name": SPC_RULES[r]["name"],
                 "direction": d, "value": rnd(xv[i], 4), "z_score": rnd(zv[i], 3)}
            )
        tr = np.flatnonzero(trig)
        rule_rows.append(
            {
                "id": r,
                "name": SPC_RULES[r]["name"],
                "definition": SPC_RULES[r]["definition"],
                "direction_meaning": SPC_RULES[r]["direction"],
                "enabled": r in enabled,
                "trigger_bars": int(trig.sum()),
                "episodes": int(len(onset)),
                "trigger_rate_pct": rnd(trig[valid].mean() * 100.0, 3) if r in enabled else None,
                "nominal_rate_pct": rnd(nominal[r], 3),
                "last_triggered_date": dates[tr[-1]].date().isoformat() if len(tr) else None,
                "active_now": is_now,
                "active_recent": is_recent,
            }
        )
    events.sort(key=lambda e: (e["date"], e["rule"]))
    events = events[-p.max_events:] if p.max_events else []

    # ---- current state -------------------------------------------------------
    if not valid[last]:
        raise Set3StrategyUnavailable("The latest bar has no usable control-chart baseline.")
    c_now, s_now, z_now = float(center.iloc[last]), float(sigma.iloc[last]), float(zv[last])
    if not active_now:
        state = "in_control"
    elif active_dirs == {"pos"}:
        state = "out_of_control_above"
    elif active_dirs == {"neg"}:
        state = "out_of_control_below"
    else:
        state = "out_of_control_other"
    current = {
        "date": dates[last].date().isoformat(),
        "value": rnd(xv[last], 4),
        "center": rnd(c_now, 4),
        "sigma": rnd(s_now, 4),
        "upper_control_limit": rnd(c_now + 3 * s_now, 4),
        "lower_control_limit": rnd(c_now - 3 * s_now, 4),
        "z_score": rnd(z_now, 3),
        "zone": _zone(z_now),
        "state": state,
        "active_rules": active_now,
        "recent_rules": recent_rules,
    }

    # ---- assumption checks (does an SPC chart suit this series?) ---------------
    xe, ze = xv[valid], zv[valid]
    acf1 = None
    if len(xe) > 3 and xe.std() > 0:
        d = xe - xe.mean()
        acf1 = float((d[1:] * d[:-1]).sum() / (d**2).sum())
    skew = kurt = None
    if len(xe) > 3 and xe.std() > 0:
        zz = (xe - xe.mean()) / xe.std()
        skew, kurt = float((zz**3).mean()), float((zz**4).mean() - 3.0)
    nominal_3s = math.erfc(3.0 / math.sqrt(2.0)) * 100.0
    obs_3s = float((np.abs(ze) > 3).mean() * 100.0)
    acf_sig = bool(abs(acf1) > 1.96 / math.sqrt(len(xe))) if acf1 is not None else None
    checks = {
        "observations": int(len(xe)),
        "lag1_autocorrelation": rnd(acf1, 3),
        "autocorrelation_significant": acf_sig,
        "skewness": rnd(skew, 3),
        "excess_kurtosis": rnd(kurt, 3),
        "beyond_3sigma_rate_pct": rnd(obs_3s, 3),
        "nominal_beyond_3sigma_rate_pct": rnd(nominal_3s, 3),
        "stationarity_note": (
            "Returns are approximately stationary, which a control chart requires."
            if p.series == "returns"
            else "Price LEVELS are non-stationary (trending): the chart behaves like a moving-average "
                 "band, so zone and run rules fire during every trend and their false-alarm rates are "
                 "not the nominal ones."
        ),
    }

    warnings: list[str] = []
    if obs_3s > 3 * nominal_3s:
        warnings.append(
            f"{obs_3s:.2f}% of bars are beyond 3 sigma versus {nominal_3s:.2f}% for a Normal process "
            f"({obs_3s / nominal_3s:.1f}x): the series is fat-tailed or its volatility is clustered, so "
            "'unusual' bars are common and rule 1 is not a rare event."
        )
    if acf_sig:
        warnings.append(
            f"Lag-1 autocorrelation is {acf1:.2f}, which is statistically significant: the "
            "independence assumption of control-chart rules does not hold."
        )
    if p.series == "price":
        warnings.append(checks["stationarity_note"])
    if len(enabled) < 7:
        warnings.append(f"Only rules {', '.join(map(str, enabled))} are enabled.")

    # ---- chart (most recent bars) ----------------------------------------------
    start = max(0, n - p.series_points)
    cen, sg = center.to_numpy(dtype=float), sigma.to_numpy(dtype=float)
    chart = []
    for i in range(start, n):
        ok = valid[i]
        chart.append(
            {
                "date": dates[i].date().isoformat(),
                "value": rnd(xv[i], 4),
                "center": rnd(cen[i], 4) if ok else None,
                "upper_control_limit": rnd(cen[i] + 3 * sg[i], 4) if ok else None,
                "lower_control_limit": rnd(cen[i] - 3 * sg[i], 4) if ok else None,
                "upper_2sigma": rnd(cen[i] + 2 * sg[i], 4) if ok else None,
                "lower_2sigma": rnd(cen[i] - 2 * sg[i], 4) if ok else None,
                "upper_1sigma": rnd(cen[i] + sg[i], 4) if ok else None,
                "lower_1sigma": rnd(cen[i] - sg[i], 4) if ok else None,
                "z_score": rnd(zv[i], 3) if ok else None,
                "rules": trig_by_bar.get(i, []),
            }
        )

    if state == "in_control":
        summary_txt = (
            f"The latest {label} ({xv[last]:.3f}) is {_zone(z_now).replace('_', ' ')} "
            f"(z = {z_now:.2f}) and no enabled rule is active: the process looks statistically in control."
        )
    else:
        names = "; ".join(f"rule {r} ({SPC_RULES[r]['name'].lower()})" for r in active_now)
        summary_txt = (
            f"The latest {label} ({xv[last]:.3f}, z = {z_now:.2f}) is statistically unusual: {names}."
        )
    points = [
        f"Centre line {c_now:.3f}, control limits {c_now - 3 * s_now:.3f} to {c_now + 3 * s_now:.3f} "
        f"(trailing {p.window}-bar baseline, sigma by {p.sigma_method.replace('_', ' ')}).",
        f"Rules active within the last {p.recent_bars} bars: "
        f"{', '.join(map(str, recent_rules)) if recent_rules else 'none'}.",
        "A rule flag says the behaviour is unusual versus the recent baseline; it does not say "
        "whether the next move will continue or reverse.",
    ]

    return to_jsonable(
        {
            "strategy_id": SPC_ID,
            "name": SPC_NAME,
            "subcategory": "Statistical Process Control",
            "symbol": ctx.symbol,
            "description": (
                "Applies a statistical-process-control (individuals) chart to returns or prices: "
                "a trailing-window centre line, +/-1/2/3-sigma limits and the seven Nelson run/zone "
                "rules to flag unusual moves, persistent shifts, trends and changes in variability."
            ),
            "calculation_version": SPC_VERSION,
            "calculation_status": "ok",
            "parameters": {
                "series": p.series,
                "return_type": p.return_type if p.series == "returns" else None,
                "window": p.window,
                "sigma_method": p.sigma_method,
                "rules_enabled": enabled,
                "recent_bars": p.recent_bars,
                "series_points": p.series_points,
                "baseline": "trailing window ending the bar BEFORE the point tested",
                "value_unit": unit,
            },
            "rules": rule_rows,
            "current": current,
            "assumption_checks": checks,
            "events": events,
            "chart_data": chart,
            "interpretation": {
                "summary": summary_txt,
                "points": points,
                "classification": state,
            },
            "assumptions": [
                f"Centre line and sigma are estimated from the trailing {p.window} bars, excluding the "
                "bar being tested, so every flag is based only on past data.",
                "Control-chart rules assume independent, roughly Normal, stationary observations.",
                "Zones are 1, 2 and 3 estimated standard deviations from the centre line.",
                "Rules implemented: standard Nelson (1984) rules 1-7.",
            ],
            "limitations": [
                "No buy / sell label is produced: an out-of-control flag does not state whether to "
                "follow (momentum) or fade (mean reversion) the move, and neither has been validated here.",
                "Fat tails, volatility clustering and autocorrelation make the rules fire more often "
                "than their nominal rates (see each rule's triggerRatePct vs nominalRatePct).",
                "The rolling baseline adapts: a sustained shift is absorbed after about one window.",
                "The article text was not part of the provided files; the seven rules are the standard "
                "published Nelson rules. If the article uses a different seven (for example Western "
                "Electric variants) the definitions should be aligned.",
            ],
            "warnings": warnings,
            "notes": [
                "nominalRatePct is the share of bars flagged for iid N(0,1) data with a KNOWN centre "
                f"and sigma ({SPC_SIM_N:,} seeded simulated points, same rule code).",
                "Episode = first bar of an uninterrupted run in which a rule's condition held; "
                "triggerBars counts every bar of such runs.",
            ],
        }
    )



# ---------------------------------------------------------------------------
# Registry - add new quantitative strategies here
# ---------------------------------------------------------------------------

QUANTITATIVE_STRATEGIES: dict[str, Set3Strategy] = {
    "randomized_investment_simulation": Set3Strategy(
        key="randomized_investment_simulation",
        title=STRATEGY_NAME,
        category="quantitative",
        compute=compute_randomized_investment_simulation,
        required_symbols=_required_symbols,
        cacheable=_cacheable,
    ),
    BAYES_ID: Set3Strategy(
        key=BAYES_ID,
        title=BAYES_NAME,
        category="quantitative",
        compute=compute_bayesian_return_risk_model,
    ),
    SPC_ID: Set3Strategy(
        key=SPC_ID,
        title=SPC_NAME,
        category="quantitative",
        compute=compute_statistical_control_chart_strategy,
    ),
}
