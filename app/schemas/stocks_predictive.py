"""
Response models for Stock Analytics -> Predictive Analytics.

    GET /api/stocks/{symbol}/predictive/linear-regression

camelCase JSON via CamelModel, wrapped in ApiResponse[...] by the router
(same conventions as every other router in the project).
"""

from __future__ import annotations

from app.schemas.common import CamelModel

LINEAR_REGRESSION_DISCLAIMER = (
    "Statistical model output for educational purposes only. Forecasts are not "
    "guaranteed future prices and are not investment advice or a recommendation "
    "to buy or sell any security."
)


class RegressionMetrics(CamelModel):
    r2: float | None = None
    mae: float | None = None
    rmse: float | None = None


class BaselineMetrics(RegressionMetrics):
    name: str
    description: str


class BaselineComparison(CamelModel):
    baseline: BaselineMetrics
    model_beats_baseline_rmse: bool | None = None
    model_beats_baseline_mae: bool | None = None
    rmse_improvement_pct: float | None = None  # positive = model RMSE lower than baseline
    mae_improvement_pct: float | None = None


class HistoricalPricePoint(CamelModel):
    date: str
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float
    volume: float | None = None


class TestPredictionPoint(CamelModel):
    date: str  # the day being predicted
    actual: float
    predicted: float
    baseline: float  # naive "tomorrow = today" prediction
    error: float  # predicted - actual


class ForecastPoint(CamelModel):
    date: str
    predicted_close: float
    step: int


class PeriodInfo(CamelModel):
    start_date: str
    end_date: str
    observations: int


class SplitInfo(CamelModel):
    method: str
    test_fraction: float
    train: PeriodInfo
    test: PeriodInfo


class ModelInfo(CamelModel):
    name: str
    library: str
    target: str
    features: list[str]
    hyperparameters: dict[str, object]
    intercept: float | None = None
    coefficients: dict[str, float] = {}
    forecast_method: str


class LinearRegressionData(CamelModel):
    symbol: str
    company_name: str | None = None
    currency: str | None = None
    period: str
    forecast_horizon_days: int
    model: ModelInfo
    split: SplitInfo
    metrics: RegressionMetrics  # test-set metrics, price scale
    train_metrics: RegressionMetrics
    baseline_comparison: BaselineComparison
    historical_data: list[HistoricalPricePoint]
    test_predictions: list[TestPredictionPoint]
    forecast: list[ForecastPoint]
    last_close: float
    last_close_date: str
    data_source: str
    last_updated: str
    warnings: list[str] = []
    notes: list[str] = []
    disclaimer: str = LINEAR_REGRESSION_DISCLAIMER


# ---------------------------------------------------------------------------
# Universe-wide listing: GET /api/stocks/predictive/linear-regression
# One compact row per stock (no chart arrays - use the per-symbol endpoint for those).
# ---------------------------------------------------------------------------


class LinearRegressionListItem(CamelModel):
    symbol: str
    company_name: str | None = None
    sector: str | None = None
    industry: str | None = None
    last_close: float
    last_close_date: str
    forecast: list[ForecastPoint]
    forecast_end_close: float
    expected_change_pct: float  # forecast end vs last close (model output, not a recommendation)
    metrics: RegressionMetrics
    baseline_rmse: float | None = None
    baseline_mae: float | None = None
    model_beats_baseline_rmse: bool | None = None
    rmse_improvement_pct: float | None = None
    train_observations: int
    test_observations: int
    warnings: list[str] = []


class LinearRegressionListResponse(CamelModel):
    universe: str
    universe_label: str | None = None
    universe_size: int
    forecast_horizon_days: int
    test_fraction: float
    results: list[LinearRegressionListItem]
    unavailable_symbols: dict[str, str] = {}
    filters_applied: dict[str, object] = {}
    model_name: str = "Linear Regression (ordinary least squares)"
    data_source: str
    data_updated_at: str
    notes: list[str] = []
    disclaimer: str = LINEAR_REGRESSION_DISCLAIMER
