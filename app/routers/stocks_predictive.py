"""
Stock Analytics -> Predictive Analytics.

    GET  /api/stocks/{symbol}/predictive/linear-regression?period=2y&forecast_days=5
    GET  /api/stocks/predictive/linear-regression                (whole universe)
    POST /api/stocks/predictive/dct-vmd                          (whole universe: DCT-MFRFNN + VMD-MFRFNN)

Independent of the ETF strategies and the stock scanners; reuses the existing
yfinance wrapper and the global error envelope.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import re
from typing import Literal

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.scanners import data as scanner_data
from app.scanners import price_fill
from app.scanners import universe as scanner_universe
from app.schemas.common import ApiResponse
from app.schemas.stocks_predictive import (
    DctVmdFailure,
    DctVmdRequest,
    DctVmdResponse,
    DctVmdStockResult,
    LinearRegressionData,
    LinearRegressionListItem,
    LinearRegressionListResponse,
)
from app.services import cache
from app.services import dct_vmd_forecasting as dv
from app.services import linear_regression_prediction as lr

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/stocks", tags=["stocks-predictive"])

_SYMBOL_RE = re.compile(r"^[A-Z0-9.\-^]{1,12}$")


@router.get(
    "/{symbol}/predictive/linear-regression",
    response_model=ApiResponse[LinearRegressionData],
)
async def get_linear_regression(
    symbol: str,
    period: Literal["6mo", "1y", "2y", "5y", "10y"] = Query("2y", description="History used to train/test"),
    forecast_days: int = Query(5, ge=1, le=30, description="Trading days to forecast"),
    test_size: float = Query(0.2, ge=0.1, le=0.4, description="Chronological test fraction"),
):
    """Linear Regression next-day-return model, trained on demand with a chronological
    train/test split, compared with a naive persistence baseline. Not investment advice."""
    sym = (symbol or "").strip().upper()
    if not _SYMBOL_RE.match(sym):
        raise HTTPException(status_code=422, detail=f"Invalid stock symbol: {symbol!r}")
    try:
        data = await lr.get_linear_regression_prediction(sym, period, forecast_days, test_size)
    except lr.PredictionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except Exception:  # noqa: BLE001
        logger.exception("Linear regression prediction failed for %s", sym)
        raise HTTPException(status_code=502, detail="The prediction could not be computed; please try again later.")
    return ApiResponse(data=data, message="; ".join(data.warnings) or None)


# ---------------------------------------------------------------------------
# All stocks at once (same idea as GET /api/scanners/canslim): one request returns
# the prediction summary for every stock of a universe, built from the stored prices.
# ---------------------------------------------------------------------------

SORT_KEYS = {
    "symbol": lambda r: r.symbol,
    "expected_change": lambda r: r.expected_change_pct,
    "r2": lambda r: (r.metrics.r2 is None, r.metrics.r2 or 0.0),
    "rmse_improvement": lambda r: (r.rmse_improvement_pct is None, r.rmse_improvement_pct or 0.0),
}


def _frame_from_rows(rows) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "open": [r.open for r in rows], "high": [r.high for r in rows],
            "low": [r.low for r in rows], "close": [r.close for r in rows],
            "volume": [r.volume for r in rows],
        },
        index=pd.DatetimeIndex([pd.Timestamp(r.date) for r in rows]),
    )


async def _run_universe_prediction(db: AsyncSession, universe_key: str, forecast_days: int, test_size: float) -> dict:
    members = await scanner_universe.get_stock_universe(db, universe_key)
    if not members:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Universe '{universe_key}' has not been ingested yet. "
                "Trigger a refresh via POST /api/admin/scanners/refresh."
            ),
        )
    symbols = [m.symbol for m in members]
    meta = {m.symbol: {"name": m.name, "sector": m.sector, "industry": m.industry} for m in members}
    rows = await scanner_data.load_prices_for_symbols(db, symbols)
    frames = {s: _frame_from_rows(r) for s, r in rows.items() if r}
    missing = {s: "No stored price history yet." for s in symbols if s not in frames}
    # CPU-bound pandas/sklearn work stays off the event loop
    results, unavailable = await asyncio.to_thread(
        lr.run_universe, frames, meta, forecast_days=forecast_days, test_fraction=test_size
    )
    return {
        "universe_size": len(symbols),
        "results": [r.model_dump(mode="json") for r in results],
        "unavailable_symbols": {**missing, **unavailable},
        "data_updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


@router.get("/predictive/linear-regression", response_model=ApiResponse[LinearRegressionListResponse])
async def list_linear_regression(
    universe: str = Query("sp500", description="Stock universe key, e.g. 'sp500'."),
    forecast_days: int = Query(5, ge=1, le=30, description="Trading days to forecast"),
    test_size: float = Query(0.2, ge=0.1, le=0.4, description="Chronological test fraction"),
    sector: str | None = Query(None, description="Filter by sector (exact, case-insensitive)"),
    only_beating_baseline: bool = Query(False, description="Only stocks whose model beats the naive baseline on test RMSE"),
    sort_by: Literal["symbol", "expected_change", "r2", "rmse_improvement"] = Query("symbol"),
    order: Literal["asc", "desc"] = Query("asc"),
    limit: int = Query(500, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    """Linear Regression prediction summary for EVERY stock in the universe in one call
    (no symbol needed). Each row has the forecast, test R2/MAE/RMSE and baseline comparison;
    use GET /api/stocks/{symbol}/predictive/linear-regression for the full chart series.
    Model output only - not investment advice."""
    source = scanner_universe.get_universe_source(universe)
    if source is None:
        raise HTTPException(status_code=404, detail=f"Unknown universe: {universe}")
    key = f"tw:v1:predictive:linear-regression:{source.key}:{forecast_days}:{test_size}"
    scan = await cache.get_or_compute(
        key, lambda: _run_universe_prediction(db, source.key, forecast_days, test_size), ttl=3600
    )

    items = [LinearRegressionListItem.model_validate(r) for r in scan["results"]]
    if sector:
        items = [r for r in items if (r.sector or "").lower() == sector.lower()]
    if only_beating_baseline:
        items = [r for r in items if r.model_beats_baseline_rmse]
    items.sort(key=SORT_KEYS[sort_by], reverse=(order == "desc"))
    total = len(items)
    data = LinearRegressionListResponse(
        universe=source.key,
        universe_label=source.label,
        universe_size=scan["universe_size"],
        forecast_horizon_days=forecast_days,
        test_fraction=test_size,
        results=items[offset : offset + limit],
        unavailable_symbols=scan["unavailable_symbols"],
        filters_applied={
            "sector": sector, "onlyBeatingBaseline": only_beating_baseline, "sortBy": sort_by,
            "order": order, "limit": limit, "offset": offset, "totalMatched": total,
        },
        data_source=lr.UNIVERSE_DATA_SOURCE,
        data_updated_at=scan["data_updated_at"],
        notes=[
            "Each stock is trained independently on its stored daily history with a chronological split.",
            "Most stocks will not beat the naive 'tomorrow equals today' baseline; check modelBeatsBaselineRmse.",
        ],
    )
    n_un = len(scan["unavailable_symbols"])
    return ApiResponse(data=data, message=f"{n_un} symbol(s) could not be modelled." if n_un else None)
# ---------------------------------------------------------------------------
# DCT-MFRFNN and VMD-MFRFNN for the whole universe in ONE request.
# Methodology and the (documented) deviations from the paper: app/services/dct_vmd_forecasting.py
# ---------------------------------------------------------------------------

DCT_VMD_METHODOLOGY = [
    "Two separate methods per stock: DCT-MFRFNN (causal DCT low-pass denoising -> fuzzy recurrent network) "
    "and VMD-MFRFNN (variational mode decomposition -> one network per mode -> summed forecast).",
    "Chronological train/test split; every training target stays inside the training segment, the "
    "denoising/decomposition at any origin only sees data up to that origin (no look-ahead).",
    "Metrics (MAE, RMSE, MAPE, directional accuracy) are out-of-sample, in price units, over evenly spaced "
    "test origins and all horizon steps, next to a naive 'price stays flat' baseline (rmseImprovementPct).",
    "The network is an MFRFNN-style model (triangular fuzzy rules, recurrent state units tuned by PSO, "
    "ridge-least-squares linear consequents); it is not a line-by-line replication of the paper.",
]


async def _load_universe_closes(db: AsyncSession, symbols: list[str], bars: int) -> dict[str, pd.Series]:
    """Lean read: the last ``bars`` adjusted closes (close as fallback) per symbol - no OHLCV frames."""
    from sqlalchemy import select

    from app.models import DailyPrice

    cutoff = datetime.datetime.now(datetime.timezone.utc).date() - datetime.timedelta(days=int(bars * 1.55) + 10)
    rows = (
        await db.execute(
            select(DailyPrice.symbol, DailyPrice.date, DailyPrice.adjusted_close, DailyPrice.close)
            .where(DailyPrice.symbol.in_(symbols), DailyPrice.date >= cutoff)
            .order_by(DailyPrice.symbol.asc(), DailyPrice.date.asc())
        )
    ).all()
    dates: dict[str, list] = {}
    values: dict[str, list] = {}
    for sym, d, adj, close in rows:
        px = adj if adj else close
        if px:
            dates.setdefault(sym, []).append(pd.Timestamp(d))
            values.setdefault(sym, []).append(float(px))
    return {s: pd.Series(v, index=pd.DatetimeIndex(dates[s])).tail(bars) for s, v in values.items()}


@router.post("/predictive/dct-vmd", response_model=ApiResponse[DctVmdResponse])
async def predict_dct_vmd(
    body: DctVmdRequest | None = None,
    db: AsyncSession = Depends(get_db),
):
    """DCT-MFRFNN and VMD-MFRFNN forecasts for EVERY stock of the universe (default S&P 500) in one
    request - no symbol is passed. Each stock is processed independently (a failure is listed in
    `failures` and never stops the others); results carry predictions and out-of-sample metrics for
    both methods. Heavy work runs in small batches off the event loop under a time budget; finished
    stocks are cached per data date and parameters, so if `pending > 0` simply call again to continue.
    Statistical model output only - not investment advice."""
    req = body or DctVmdRequest()
    source = scanner_universe.get_universe_source(req.universe)
    if source is None:
        raise HTTPException(status_code=404, detail=f"Unknown universe: {req.universe}")
    members = await scanner_universe.get_stock_universe(db, source.key)
    if not members:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Universe '{source.key}' has not been ingested yet. "
                "Trigger a refresh via POST /api/admin/scanners/refresh."
            ),
        )
    if req.max_stocks:
        members = members[: req.max_stocks]
    symbols = [str(m.symbol).upper() for m in members]
    meta = {str(m.symbol).upper(): {"name": m.name, "sector": m.sector} for m in members}
    closes = await _load_universe_closes(db, symbols, req.history_bars)
    # stored prices first; Yahoo only for symbols that are missing / too short / stale
    closes, _ = await price_fill.fill_missing_prices(
        closes, symbols, min_bars=dv.MIN_BARS, calendar_days=int(req.history_bars * 1.55) + 10
    )
    closes = {s: v.tail(req.history_bars) for s, v in closes.items()}
    no_history = [s for s in symbols if s not in closes]
    series = {s: closes[s] for s in symbols if s in closes}

    cfg = dv.Config(
        horizon=req.horizon, test_fraction=req.test_fraction, evaluation_origins=req.evaluation_origins,
        dct_cutoff_percent=req.dct_cutoff_percent, vmd_modes=req.vmd_modes,
    )
    run = await dv.forecast_universe(
        series, meta, cfg, time_budget_seconds=req.time_budget_seconds, use_cache=req.use_cache
    )
    failures = [DctVmdFailure(symbol=s, reason="No price history: none stored and none returned by Yahoo Finance.") for s in no_history]
    failures += [DctVmdFailure.model_validate(f) for f in run["failures"]]
    results = [DctVmdStockResult.model_validate(r) for r in run["results"]]
    results.sort(key=lambda r: r.symbol)
    pending = len(run["pending"])
    data = DctVmdResponse(
        universe=source.key, universe_label=source.label, universe_size=len(symbols),
        processed=len(results), failed=len(failures), pending=pending, complete=pending == 0,
        model=dv.MODEL_NAME, horizon=req.horizon, test_fraction=req.test_fraction,
        results=results, failures=failures, cache_hits=run["cache_hits"],
        elapsed_seconds=run["elapsed_seconds"], methodology=DCT_VMD_METHODOLOGY,
        notes=[
            "Prices are adjusted closes (stored first, Yahoo Finance when missing or stale); forecast "
            "dates skip weekends only (not market holidays).",
            "The live forecast re-uses the networks trained on the training segment (no refit on the test data).",
            "Most stocks will not beat the naive baseline out of sample; check metrics.rmseImprovementPct.",
        ],
        data_updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )
    parts = []
    if pending:
        parts.append(f"{pending} stock(s) were not processed within the time budget; call again to continue (finished stocks are cached).")
    if failures:
        parts.append(f"{len(failures)} stock(s) could not be modelled; see failures.")
    return ApiResponse(data=data, message=" ".join(parts) or None)
