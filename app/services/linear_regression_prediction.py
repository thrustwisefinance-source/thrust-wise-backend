"""
Linear Regression stock prediction (Stock Analytics -> Predictive Analytics).

Everything model-related lives here; the router (app/routers/stocks_predictive.py)
only validates input and maps errors to HTTP. Historical data comes from the
existing yfinance wrapper (app.scanners.yfinance_client) - no new data source.

Method
------
* Target: the NEXT trading day's log return of the close, ``ln(C[t+1] / C[t])``.
  Predicting returns (not price levels) keeps the regression stationary; the
  predicted price is ``C[t] * exp(predicted return)``.
* Features at row ``t`` use only data up to and including day ``t``'s close
  (lagged returns, moving-average ratios, volatility, volume ratio, intraday
  range). The target of row ``t`` is day ``t+1``; the last row has no target
  and is never used for training or evaluation.
* Chronological split (first ``1 - test_fraction`` of rows train, the rest
  test). No shuffling. The model is trained on the training rows only to
  produce the test metrics.
* Baseline: the naive persistence forecast "tomorrow's close = today's close".
* Future forecast: the model is re-fitted on ALL supervised rows and applied
  recursively; future OHLCV is unknown so each synthetic bar uses the
  predicted close, the recent median volume and the recent average range.
  Uncertainty grows with every step.
"""

from __future__ import annotations

import datetime
import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from app.schemas.stocks_predictive import (
    BaselineComparison,
    BaselineMetrics,
    ForecastPoint,
    HistoricalPricePoint,
    LinearRegressionData,
    ModelInfo,
    PeriodInfo,
    RegressionMetrics,
    SplitInfo,
    TestPredictionPoint,
)
from app.scanners import yfinance_client

logger = logging.getLogger(__name__)

DATA_SOURCE = "Yahoo Finance via yfinance (daily OHLCV, unadjusted)"
PERIOD_DAYS = {"6mo": 183, "1y": 365, "2y": 730, "5y": 1826, "10y": 3652}
FEATURE_NAMES = [
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "sma5_ratio",
    "sma10_ratio",
    "sma20_ratio",
    "volatility_10d",
    "volume_ratio_20d",
    "hl_range_pct",
    "oc_return",
]
MIN_SUPERVISED_ROWS = 100  # below this the request is rejected
RECOMMENDED_SUPERVISED_ROWS = 250  # below this a warning is returned
MIN_TEST_ROWS = 20
MAX_HISTORY_POINTS = 1000
MAX_TEST_POINTS = 500
STALE_DATA_DAYS = 7


class PredictionError(Exception):
    """Base for errors with a client-safe message; ``status_code`` maps to HTTP."""

    status_code = 400


class SymbolDataNotFound(PredictionError):
    status_code = 404


class InsufficientHistory(PredictionError):
    status_code = 422


# ---------------------------------------------------------------------------
# Pure calculation helpers (unit-tested without network access)
# ---------------------------------------------------------------------------


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a yfinance history frame: tz-naive date index, numeric columns,
    positive close, no duplicate dates, ascending."""
    out = df.copy()
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.rename(columns={c: c.lower() for c in out.columns})
    for col in ("open", "high", "low", "close", "volume"):
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out[out["close"].notna() & (out["close"] > 0)]
    # a missing open/high/low falls back to the close so the features stay defined
    for col in ("open", "high", "low"):
        out[col] = out[col].where(out[col] > 0, out["close"])
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0)
    return out[["open", "high", "low", "close", "volume"]]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix; row ``t`` only uses data up to and including day ``t``."""
    close = df["close"]
    log_close = np.log(close)
    ret_1 = log_close.diff()
    feats = pd.DataFrame(index=df.index)
    feats["ret_1d"] = ret_1
    feats["ret_5d"] = log_close.diff(5)
    feats["ret_10d"] = log_close.diff(10)
    for n in (5, 10, 20):
        feats[f"sma{n}_ratio"] = close / close.rolling(n).mean() - 1.0
    feats["volatility_10d"] = ret_1.rolling(10).std()
    vol_mean = df["volume"].rolling(20).mean()
    feats["volume_ratio_20d"] = (df["volume"] / vol_mean.where(vol_mean > 0)).fillna(1.0)
    feats["hl_range_pct"] = (df["high"] - df["low"]) / close
    feats["oc_return"] = close / df["open"] - 1.0
    return feats[FEATURE_NAMES].replace([np.inf, -np.inf], np.nan)


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> RegressionMetrics:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(actual) == 0:
        return RegressionMetrics()
    err = predicted - actual
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    return RegressionMetrics(
        r2=_r(r2, 4),
        mae=_r(np.mean(np.abs(err)), 4),
        rmse=_r(math.sqrt(np.mean(err**2)), 4),
    )


def _r(value, digits: int = 4) -> float | None:
    if value is None:
        return None
    f = float(value)
    return round(f, digits) if math.isfinite(f) else None


def _pct_improvement(model: float | None, base: float | None) -> float | None:
    if model is None or base is None or base == 0:
        return None
    return round((base - model) / base * 100.0, 2)


def forecast_dates(last_date: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    """Next ``horizon`` weekdays after ``last_date`` (exchange holidays are not modelled)."""
    return pd.bdate_range(last_date + pd.Timedelta(days=1), periods=horizon)


def recursive_forecast(
    model: LinearRegression, history: pd.DataFrame, horizon: int
) -> tuple[pd.DatetimeIndex, list[float]]:
    """Roll the fitted model forward ``horizon`` steps. Each synthetic bar uses the
    predicted close, the median volume of the last 20 bars and the average recent
    high-low range (future OHLCV is unknown)."""
    dates = forecast_dates(history.index[-1], horizon)
    work = history.copy()
    recent = work.tail(20)
    med_volume = float(recent["volume"].median())
    avg_range = float(((recent["high"] - recent["low"]) / recent["close"]).mean())
    preds: list[float] = []
    for d in dates:
        feats = build_features(work).iloc[[-1]]
        if feats.isna().any(axis=None):  # defensive: warm-up guaranteed by the row minimum
            raise InsufficientHistory("Not enough history to compute the forecast features.")
        pred_ret = float(model.predict(feats.to_numpy())[0])
        nxt = float(work["close"].iloc[-1]) * math.exp(pred_ret)
        preds.append(nxt)
        work.loc[d] = {
            "open": nxt,
            "high": nxt * (1 + avg_range / 2),
            "low": nxt * (1 - avg_range / 2),
            "close": nxt,
            "volume": med_volume,
        }
    return dates, preds


def run_linear_regression(
    ohlcv: pd.DataFrame,
    *,
    symbol: str,
    period: str,
    forecast_days: int,
    test_fraction: float,
    company_name: str | None = None,
    currency: str | None = None,
    now: datetime.datetime | None = None,
) -> LinearRegressionData:
    """Train + evaluate + forecast on an already fetched OHLCV frame."""
    df = normalize_ohlcv(ohlcv)
    feats = build_features(df)
    target = np.log(df["close"].shift(-1) / df["close"])  # day t+1's log return; NaN on the last row
    supervised = feats.join(target.rename("target")).dropna()
    n = len(supervised)
    if n < MIN_SUPERVISED_ROWS:
        raise InsufficientHistory(
            f"Only {n} usable trading days are available for {symbol} after feature warm-up; "
            f"at least {MIN_SUPERVISED_ROWS} are required. Try a longer period."
        )
    split = int(n * (1.0 - test_fraction))
    if n - split < MIN_TEST_ROWS:
        raise InsufficientHistory(
            f"The test set would contain only {n - split} days (minimum {MIN_TEST_ROWS}). "
            "Use a longer period or a larger test fraction."
        )

    train, test = supervised.iloc[:split], supervised.iloc[split:]
    x_train, y_train = train[FEATURE_NAMES].to_numpy(), train["target"].to_numpy()
    x_test = test[FEATURE_NAMES].to_numpy()

    model = LinearRegression()
    model.fit(x_train, y_train)

    close = df["close"]
    # --- test set (price scale): row t predicts the close of the next trading day
    test_close_t = close.loc[test.index].to_numpy()
    test_actual = close.shift(-1).loc[test.index].to_numpy()
    test_pred = test_close_t * np.exp(model.predict(x_test))
    test_base = test_close_t  # naive persistence
    next_dates = pd.Series(df.index, index=df.index).shift(-1).loc[test.index]

    train_close_t = close.loc[train.index].to_numpy()
    train_actual = close.shift(-1).loc[train.index].to_numpy()
    train_pred = train_close_t * np.exp(model.predict(x_train))

    metrics = regression_metrics(test_actual, test_pred)
    train_metrics = regression_metrics(train_actual, train_pred)
    base_m = regression_metrics(test_actual, test_base)
    comparison = BaselineComparison(
        baseline=BaselineMetrics(
            name="Naive persistence",
            description="Predicts that the next day's close equals today's close.",
            **base_m.model_dump(),
        ),
        model_beats_baseline_rmse=(
            metrics.rmse < base_m.rmse if metrics.rmse is not None and base_m.rmse is not None else None
        ),
        model_beats_baseline_mae=(
            metrics.mae < base_m.mae if metrics.mae is not None and base_m.mae is not None else None
        ),
        rmse_improvement_pct=_pct_improvement(metrics.rmse, base_m.rmse),
        mae_improvement_pct=_pct_improvement(metrics.mae, base_m.mae),
    )

    # --- future forecast: refit on every supervised row (no test rows are scored with it)
    final = LinearRegression().fit(supervised[FEATURE_NAMES].to_numpy(), supervised["target"].to_numpy())
    f_dates, f_preds = recursive_forecast(final, df, forecast_days)

    # --- response assembly
    def _iso(ts) -> str:
        return pd.Timestamp(ts).date().isoformat()

    hist = df.tail(MAX_HISTORY_POINTS)
    historical = [
        HistoricalPricePoint(
            date=_iso(i), open=_r(r.open, 4), high=_r(r.high, 4), low=_r(r.low, 4),
            close=_r(r.close, 4), volume=_r(r.volume, 0),
        )
        for i, r in hist.iterrows()
    ]
    t_tail = slice(-MAX_TEST_POINTS, None)
    test_points = [
        TestPredictionPoint(
            date=_iso(d), actual=_r(a, 4), predicted=_r(p, 4), baseline=_r(b, 4), error=_r(p - a, 4)
        )
        for d, a, p, b in zip(
            next_dates.to_numpy()[t_tail], test_actual[t_tail], test_pred[t_tail], test_base[t_tail]
        )
    ]
    forecast = [
        ForecastPoint(date=_iso(d), predicted_close=_r(p, 4), step=i + 1)
        for i, (d, p) in enumerate(zip(f_dates, f_preds))
    ]

    last_date = df.index[-1]
    now = now or datetime.datetime.now(datetime.timezone.utc)
    warnings = _build_warnings(n, metrics, base_m, comparison, last_date, now, forecast_days, len(df))

    return LinearRegressionData(
        symbol=symbol,
        company_name=company_name,
        currency=currency,
        period=period,
        forecast_horizon_days=forecast_days,
        model=ModelInfo(
            name="Linear Regression (ordinary least squares)",
            library="scikit-learn LinearRegression",
            target="Next trading day's log return; predicted close = close * exp(predicted return)",
            features=FEATURE_NAMES,
            hyperparameters={"fit_intercept": True, "test_fraction": test_fraction},
            intercept=_r(model.intercept_, 8),
            coefficients={k: _r(v, 8) for k, v in zip(FEATURE_NAMES, model.coef_)},
            forecast_method=(
                "Recursive one-step-ahead forecast from a model re-fitted on all rows; future "
                "volume and intraday range are held at recent typical values."
            ),
        ),
        split=SplitInfo(
            method="Chronological split (no shuffling); model trained on the earlier rows only",
            test_fraction=test_fraction,
            train=PeriodInfo(start_date=_iso(train.index[0]), end_date=_iso(train.index[-1]), observations=len(train)),
            test=PeriodInfo(start_date=_iso(test.index[0]), end_date=_iso(test.index[-1]), observations=len(test)),
        ),
        metrics=metrics,
        train_metrics=train_metrics,
        baseline_comparison=comparison,
        historical_data=historical,
        test_predictions=test_points,
        forecast=forecast,
        last_close=_r(df["close"].iloc[-1], 4),
        last_close_date=_iso(last_date),
        data_source=DATA_SOURCE,
        last_updated=now.isoformat(),
        warnings=warnings,
        notes=[
            "Test-period 'date' is the day being predicted; its prediction only uses data up to the previous close.",
            "Metrics are in price units (R2 is computed on price levels, which is flattered by price "
            "persistence - compare against the baseline, not against 1.0).",
            "Forecast dates skip weekends only; exchange holidays are not modelled.",
        ],
    )


def _build_warnings(
    n_rows: int,
    metrics: RegressionMetrics,
    base: RegressionMetrics,
    comparison: BaselineComparison,
    last_date: pd.Timestamp,
    now: datetime.datetime,
    horizon: int,
    total_rows: int,
) -> list[str]:
    w: list[str] = []
    if n_rows < RECOMMENDED_SUPERVISED_ROWS:
        w.append(
            f"Only {n_rows} training/testing days were available (>= {RECOMMENDED_SUPERVISED_ROWS} "
            "recommended); the estimates are unreliable."
        )
    if metrics.r2 is not None and metrics.r2 < 0:
        w.append("Test R2 is negative: the model fits the test period worse than a constant mean.")
    if comparison.model_beats_baseline_rmse is False:
        w.append(
            "The model does not beat the naive persistence baseline on test RMSE; it adds no demonstrated "
            "predictive value over 'tomorrow equals today'."
        )
    elif comparison.model_beats_baseline_rmse and (comparison.rmse_improvement_pct or 0) < 1.0:
        w.append("The improvement over the baseline is marginal (< 1% RMSE) and is likely within noise.")
    if horizon > 5:
        w.append(
            f"A {horizon}-day recursive forecast compounds prediction error; treat later days as "
            "especially uncertain."
        )
    age = (now.date() - last_date.date()).days
    if age > STALE_DATA_DAYS:
        w.append(f"The latest price bar is {age} days old; the data may be stale or the symbol inactive.")
    return w


# ---------------------------------------------------------------------------
# Async entry point used by the router
# ---------------------------------------------------------------------------


async def get_linear_regression_prediction(
    symbol: str, period: str, forecast_days: int, test_fraction: float
) -> LinearRegressionData:
    import asyncio

    end = datetime.datetime.now(datetime.timezone.utc).date()
    start = end - datetime.timedelta(days=PERIOD_DAYS[period])
    raw = await yfinance_client.fetch_price_history_range(symbol, start, end)
    if raw is None or len(raw) == 0:
        raise SymbolDataNotFound(
            f"No historical price data was returned for '{symbol}'. The symbol may be invalid "
            "or the data provider is temporarily unavailable."
        )
    info = await yfinance_client.fetch_info(symbol)  # best effort: None on failure
    name = (info or {}).get("longName") or (info or {}).get("shortName")
    currency = (info or {}).get("currency")
    # CPU-bound sklearn/pandas work stays off the event loop
    return await asyncio.to_thread(
        run_linear_regression,
        raw,
        symbol=symbol,
        period=period,
        forecast_days=forecast_days,
        test_fraction=test_fraction,
        company_name=name,
        currency=currency,
    )


# ---------------------------------------------------------------------------
# Universe-wide run (all stocks at once, like the CANSLIM scanner)
# ---------------------------------------------------------------------------

UNIVERSE_DATA_SOURCE = "ThrustWise stored daily OHLCV (ingested from Yahoo Finance via yfinance)"


def summarize_prediction(data: LinearRegressionData, meta: dict | None = None):
    """Compact list row from a full per-symbol result."""
    from app.schemas.stocks_predictive import LinearRegressionListItem

    meta = meta or {}
    end_close = data.forecast[-1].predicted_close
    cmp_ = data.baseline_comparison
    return LinearRegressionListItem(
        symbol=data.symbol,
        company_name=meta.get("name") or data.company_name,
        sector=meta.get("sector"),
        industry=meta.get("industry"),
        last_close=data.last_close,
        last_close_date=data.last_close_date,
        forecast=data.forecast,
        forecast_end_close=end_close,
        expected_change_pct=round((end_close / data.last_close - 1.0) * 100.0, 2),
        metrics=data.metrics,
        baseline_rmse=cmp_.baseline.rmse,
        baseline_mae=cmp_.baseline.mae,
        model_beats_baseline_rmse=cmp_.model_beats_baseline_rmse,
        rmse_improvement_pct=cmp_.rmse_improvement_pct,
        train_observations=data.split.train.observations,
        test_observations=data.split.test.observations,
        warnings=data.warnings,
    )


def run_universe(
    frames: dict[str, pd.DataFrame],
    meta_by_symbol: dict[str, dict],
    *,
    forecast_days: int,
    test_fraction: float,
) -> tuple[list, dict[str, str]]:
    """Run the model for every symbol; a failing symbol is reported, never fatal."""
    results, unavailable = [], {}
    for symbol, frame in frames.items():
        try:
            full = run_linear_regression(
                frame, symbol=symbol, period="stored history", forecast_days=forecast_days,
                test_fraction=test_fraction, company_name=(meta_by_symbol.get(symbol) or {}).get("name"),
            )
            results.append(summarize_prediction(full, meta_by_symbol.get(symbol)))
        except PredictionError as exc:
            unavailable[symbol] = str(exc)
        except Exception:  # noqa: BLE001 - one bad symbol must not break the universe
            logger.exception("Linear regression failed for %s", symbol)
            unavailable[symbol] = "Computation failed for this symbol."
    return results, unavailable
