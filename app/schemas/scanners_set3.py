"""
Router-level schemas for the Set 3 stock-scanner endpoints
(app/routers/scanners_set3.py). The models live next to the scanner; this module
re-exports them under the router-schema namespace. app/schemas/scanners.py
(CANSLIM) is not modified.

    GET /api/scanners/quantitative_set3 (default scanner)            -> CompositeScanResponse
    GET /api/scanners/quantitative_set3?scanner=dividend_stock_screener -> DividendScreenerResponse
"""

from app.scanners.set_3_scanners.schemas.dividend import (
    DividendScreenerResponse,
    DividendStockResult,
)
from app.scanners.set_3_scanners.schemas.quantitative import (
    SCANNER_ID,
    CompositeFilters,
    CompositeScanResponse,
    ConditionResult,
    GroupScore,
    Pagination,
    RankedStockScore,
    StockScoreResult,
)

__all__ = [
    "SCANNER_ID",
    "CompositeFilters",
    "CompositeScanResponse",
    "ConditionResult",
    "DividendScreenerResponse",
    "DividendStockResult",
    "GroupScore",
    "Pagination",
    "RankedStockScore",
    "StockScoreResult",
]
