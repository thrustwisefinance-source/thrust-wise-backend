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
# ---------------------------------------------------------------------------
# DCT-MFRFNN and VMD-MFRFNN (POST /api/stocks/predictive/dct-vmd)
# ---------------------------------------------------------------------------

from pydantic import Field  # noqa: E402


class DctVmdRequest(CamelModel):
    """Request body. Everything has a default: ``{}`` forecasts the whole S&P 500."""

    universe: str = Field("sp500", max_length=40, description="Stock universe key (default: S&P 500).")
    horizon: int = Field(5, ge=1, le=10, description="Forecast steps (trading days). The paper uses 1, 3 and 5.")
    test_fraction: float = Field(0.2, ge=0.1, le=0.4, description="Chronological test share of the history.")
    history_bars: int = Field(750, ge=300, le=1500, description="Most recent daily bars used per stock.")
    evaluation_origins: int = Field(12, ge=3, le=40, description="Evenly spaced test origins the metrics are computed on.")
    dct_cutoff_percent: float = Field(85.0, ge=50, le=95, description="Share (%) of highest DCT frequencies removed.")
    vmd_modes: int = Field(4, ge=2, le=6, description="Number of VMD modes (one network each).")
    time_budget_seconds: int = Field(120, ge=10, le=270, description="Stop starting new stocks after this many seconds; finished stocks are cached and the next call continues.")
    max_stocks: int | None = Field(None, ge=1, le=1000, description="Only the first N stocks of the universe (testing aid).")
    use_cache: bool = Field(True, description="Reuse cached per-stock results (same data date and parameters).")


class DctVmdPrediction(CamelModel):
    step: int
    date: str
    predicted_price: float
    predicted_change_pct: float  # versus the last close


class DctVmdHorizonMetrics(CamelModel):
    step: int
    mae: float
    rmse: float
    baseline_rmse: float
    directional_accuracy: float | None = None


class DctVmdMetrics(CamelModel):
    """Out-of-sample metrics in price units, averaged over all horizons and evaluation origins."""

    mae: float
    rmse: float
    mape: float
    directional_accuracy: float | None = None  # % of origins/horizons whose direction was right
    baseline_rmse: float  # naive "price stays at the origin level"
    rmse_improvement_pct: float | None = None  # positive = better than the naive baseline
    evaluation_origins: int
    train_observations: int
    test_observations: int
    horizon_metrics: list[DctVmdHorizonMetrics] = []


class DctVmdMethodResult(CamelModel):
    status: str  # ok | failed
    error: str | None = None
    predictions: list[DctVmdPrediction] = []
    metrics: DctVmdMetrics | None = None


class DctVmdStockResult(CamelModel):
    symbol: str
    company_name: str | None = None
    sector: str | None = None
    last_close: float
    last_date: str
    dct_mfrfnn: DctVmdMethodResult
    vmd_mfrfnn: DctVmdMethodResult


class DctVmdFailure(CamelModel):
    symbol: str
    reason: str


class DctVmdResponse(CamelModel):
    universe: str
    universe_label: str
    universe_size: int  # stocks of the (possibly max_stocks-limited) request
    processed: int  # stocks with at least one successful method
    failed: int  # stocks that could not be modelled (see failures)
    pending: int  # not attempted because the time budget ran out (call again to continue)
    complete: bool
    model: str
    horizon: int
    test_fraction: float
    results: list[DctVmdStockResult]
    failures: list[DctVmdFailure]
    cache_hits: int = 0
    elapsed_seconds: float = 0.0
    methodology: list[str] = []
    notes: list[str] = []
    disclaimer: str = LINEAR_REGRESSION_DISCLAIMER
    data_updated_at: str | None = None
