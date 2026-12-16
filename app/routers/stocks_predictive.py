"""
Stock Analytics -> Predictive Analytics.

    GET /api/stocks/{symbol}/predictive/linear-regression?period=2y&forecast_days=5

Independent of the ETF strategies and the stock scanners; reuses the existing
yfinance wrapper and the global error envelope.
"""

from __future__ import annotations

import logging
import re
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from app.schemas.common import ApiResponse
from app.schemas.stocks_predictive import LinearRegressionData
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
