from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    database_url: str
    redis_url: str = "redis://localhost:6379/0"
    eodhd_api_token: str

    environment: str = "development"
    cors_origins: str = "http://localhost:3000"

    # Cache TTL — EOD data is stale after 24 h on trading days
    cache_ttl_seconds: int = 86400
    # How far back to seed historical OHLCV data
    ingestion_history_years: int = 5

    # Annual risk-free rate used for Sharpe ratio (decimal, e.g. 0.045 = 4.5%)
    risk_free_rate: float = 0.045

    # --- Operational gates ---
    # Set to false in production; Alembic owns the schema there.
    auto_create_tables: bool = True
    # Set to false for extra replicas so only one instance runs the scheduler.
    run_scheduler: bool = True
    # When set, enables POST /api/admin/refresh guarded by X-Admin-Token header.
    # When empty, the admin endpoint returns 404 (invisible).
    admin_api_token: str = ""

    # --- CANSLIM stock scanner ingestion (app/scanners/) ---
    # Comma-separated universe keys (see app.scanners.universe.UNIVERSE_REGISTRY)
    # to refresh automatically on the nightly scanner schedule below.
    # Empty by default: a ~500-stock universe refresh is a meaningfully
    # larger/slower job than the six-ETF nightly ingestion, so it is
    # opt-in rather than running unconditionally on every deploy. Use
    # POST /api/admin/scanners/refresh for an on-demand first ingestion.
    scanner_universes_to_ingest: str = ""
    # Set to false for extra replicas so only one instance runs the
    # scanner scheduler (same convention as run_scheduler above).
    run_scanner_scheduler: bool = False
    # How far back to seed historical OHLCV data for the scanner (stocks
    # + the "^GSPC" market index) via yfinance. Deliberately separate
    # from `ingestion_history_years` above (which is the OLD EODHD-based
    # ETF pipeline's setting) so the two pipelines' knobs don't get
    # tangled together. 2 years comfortably covers the 252-trading-day
    # lookback (L) and 52-week high (N) with room to spare, without
    # re-downloading years of daily bars on every scanner refresh.
    scanner_price_history_years: int = 2

    # --- Stock details (GET /api/scanners/stocks/{symbol}) + Set 3 scanner ---
    # PostgreSQL is the primary source; Yahoo is only hit to fill a missing
    # snapshot or refresh one older than this many hours.
    stock_details_ttl_hours: int = 24
    # Refresh missing/stale snapshots from yfinance when a details request
    # finds them (missing -> awaited once; stale -> served, refreshed in the
    # background). Disable to make the endpoint strictly read-only.
    stock_details_on_demand_refresh: bool = True
    # Minimum minutes between provider attempts for one symbol (failures
    # included), so a bad/rate-limited symbol is never hammered.
    stock_details_refresh_cooldown_minutes: int = 15
    # Upper bound on an awaited on-demand refresh.
    stock_details_refresh_timeout_seconds: int = 25
    # GET /api/scanners/stocks: symbols refreshed at once in the background,
    # and how many more may wait for a worker (per process).
    stock_list_refresh_concurrency: int = 2
    stock_list_refresh_max_pending: int = 50
    # Set 3 scanner: how old (hours) stored fundamentals may be before the
    # scanner re-fetches them live, and how many calendar days old the last
    # stored daily bar may be before prices are re-fetched live.
    scanner_fundamentals_max_age_hours: int = 72
    scanner_price_max_age_days: int = 5

    # --- ETF holdings explorer (GET /api/etfs/{symbol}?include_holdings=true) ---
    # SEC EDGAR requires automated clients to identify themselves. Set this to e.g.
    # "YourApp/1.0 (ops@yourdomain.com)"; empty uses a generic client name.
    sec_edgar_user_agent: str = ""

    # --- Graham growth-valuation formula (strategy `graham_valuation`) ---
    # The AAA corporate bond yield (percent units: 5.1 means 5.1%) has NO
    # data source in this backend (and no new provider is added for it), so
    # it is operator-supplied. When unset, graham_valuation reports
    # status "unavailable" - no default yield is ever assumed. Set
    # GRAHAM_AAA_YIELD_PERCENT together with GRAHAM_AAA_YIELD_AS_OF
    # (observation date, e.g. 2026-10-20) and, ideally,
    # GRAHAM_AAA_YIELD_SOURCE (e.g. "Moody's Seasoned Aaa, FRED series AAA").
    graham_aaa_yield_percent: float | None = None
    graham_aaa_yield_as_of: str = ""
    graham_aaa_yield_source: str = "Operator-configured (GRAHAM_AAA_YIELD_PERCENT)"
    # Margin of safety (percent below the estimated value) used for the
    # margin-of-safety price and price_within_margin_of_safety flag.
    graham_margin_of_safety_percent: float = 30.0

    @property
    def scanner_universes_to_ingest_list(self) -> list[str]:
        return [u.strip() for u in self.scanner_universes_to_ingest.split(",") if u.strip()]

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",")]


settings = Settings()
