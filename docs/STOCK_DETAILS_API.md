# Stock details API + Set 3 scanner data integration

## Endpoints (separate responsibilities)

| Endpoint | Purpose | Reads |
|---|---|---|
| `GET /api/scanners/stocks` | Paginated listing with full details per stock (default `limit` 25, max 500) | `stock_universe_members`, `stock_fundamentals_snapshots`, `daily_prices` |
| `GET /api/scanners/stocks/{symbol}` | Complete available details for one stock | `stock_fundamentals_snapshots`, `daily_prices`, `stock_universe_members` |
| `GET /api/scanners/quantitative_set3` | Stock Scanner / Quantitative Set 3. `scanner=technical_fundamental_composite_scoring` (default; replaces the former `POST` on the same path) or `scanner=dividend_stock_screener` | `daily_prices`, `stock_fundamentals_snapshots`; yfinance only as bounded fallback |

## Response of `GET /stocks/{symbol}`

`ApiResponse { success, message, data }`. `data` holds `symbol`, `universe`, `provider`, `lastUpdated`,
`freshness`, `dataAvailability` and the sections `companyProfile`, `marketData`, `valuationMetrics`,
`financialInformation`, `profitability`, `balanceSheet`, `ownership`, `dividends`.

* Every metric is nullable: `null` = the provider/database has no value. Nothing is defaulted or guessed.
  `dataAvailability.sections.<name>` gives `status` (complete | partial | unavailable), `availableFields`,
  `totalFields`, `missingFields` (camelCase, same keys as the section) and `source`.
* Ratios stay fractions (0.25 = 25%): margins, ROE/ROA, growth, ownership, payout ratio, dividend yield.
* `balanceSheet.debtToEquity` is a ratio (Yahoo's percentage / 100); the raw Yahoo value is `debtToEquityProviderValue`.
* `marketData` price/previous close/volume/average volume (63-day)/52-week range come from `daily_prices`
  (`priceSource`); beta and market cap come from the snapshot. The provider's own snapshot values are only a
  labelled fallback (`priceSource: provider_snapshot`).
* `dividends.dividendYield` is derived as annual rate / price (Yahoo's `dividendYield` changed units in 2025 and is not used).
* `companyProfile.description` is Yahoo's `longBusinessSummary`; `businessSummary` is a short excerpt derived from it.
* `ownership.institutionalHoldersCount` is the length of Yahoo's top-holders table (a lower bound).
* 404 = symbol in no universe and no snapshot (no provider call is made); 422 = malformed symbol.

## Rows of `GET /stocks`

Each `stocks[]` item has the original `symbol`, `name`, `sector`, `industry`, `exchange` (as stored in
`stock_universe_members`, which is what `search` / `sector` filter on) plus every field of the single-stock
response. `companyProfile` prefers provider values, so its sector/exchange can differ from the flat ones.

Four SQL queries per request whatever the page size. The response never waits for Yahoo: missing or stale
symbols are queued and refreshed in the background, `STOCK_LIST_REFRESH_CONCURRENCY` (2) at a time with at
most `STOCK_LIST_REFRESH_MAX_PENDING` (50) waiting; the rest report `refreshStatus = deferred`. The queue is
per process. Background refreshes update fundamentals only; `daily_prices` is filled by the nightly/admin refresh.

## Freshness / refresh strategy (`GET /stocks/{symbol}`)

* Fresh snapshot (< `STOCK_DETAILS_TTL_HOURS`, default 24h): served from PostgreSQL, no Yahoo call.
* Missing snapshot (or one written before migration 0006): one awaited yfinance refresh (bounded by
  `STOCK_DETAILS_REFRESH_TIMEOUT_SECONDS`), then served from PostgreSQL.
* Stale snapshot: served immediately, refreshed in the background (`freshness.refreshStatus = refresh_scheduled`).
* One in-flight refresh per symbol; per-symbol cooldown after every attempt
  (`STOCK_DETAILS_REFRESH_COOLDOWN_MINUTES`, in-process + `last_refresh_attempt_at` on the row).
* A failed refresh never overwrites good data and never makes it look fresh (`fetched_at` only moves on success).
* The nightly/admin bulk refresh (`POST /api/admin/scanners/refresh`) now fills the new columns too.
* `STOCK_DETAILS_ON_DEMAND_REFRESH=false` makes the endpoint strictly read-only.

## Set 3 scanners

### Technical-Fundamental Composite Scoring (GET)

`GET /api/scanners/quantitative_set3?scanner=technical_fundamental_composite_scoring&universe=sp500&ma_period=50&rsi_period=14&rsi_upper_threshold=70&forward_pe_threshold=20&debt_to_equity_threshold=1&min_score=3&only_complete=false&sector=&sort=rank&limit=100&offset=0`
scans the whole stored universe (no symbol list, no request body) and returns ranked, paginated results with
`rank`, company data, `classification`, `technicalScore`, `fundamentalScore` and the unchanged four-condition score.

### Dividend Stock Screener

`GET /api/scanners/quantitative_set3?scanner=dividend_stock_screener&universe=sp500&min_yield=2&max_payout_ratio=70&min_dividend_growth=3&min_consistency_years=5&dividend_payers_only=true&sustainability=strong&cut_risk=low&sort=score&limit=100`
(DB-first, yfinance only; stored dividend history is limited to the 20 most recent payments).

### Details of the composite scoring (`quantitative_set3`)

Scoring rules and thresholds are unchanged (price > MA, RSI < 70, forward P/E < 20, D/E < 1, strict "below";
RSI < 30 stays a separate flag). `calculationVersion` is `tfcs-1.1.0` so cached 1.0.0 entries are not reused.

* Inputs: stored closes + stored `forward_pe` / `debt_to_equity_provider_value` first (2-3 batched queries for the
  whole request); live yfinance only for a piece that is missing or too old
  (`SCANNER_PRICE_MAX_AGE_DAYS`, `SCANNER_FUNDAMENTALS_MAX_AGE_HOURS`). If the live call fails, older stored data is
  used and labelled. If PostgreSQL is unreachable the scan falls back to the previous live-only behaviour.
* Each result reports `dataAvailability.priceSource` / `fundamentalsSource` / `fundamentalsAsOf`.
* Each condition has `explanation` (why it passed/failed/was not evaluated) and `dataIssue`:
  `none | missing | invalid | not_applicable | calculation_failed`. Missing/invalid data is never a failed condition
  (`score: null`). `dataAvailability.missingInputs / invalidInputs / notApplicableInputs / failedCalculations` list the inputs.

## Database (migration `0006_stock_details`, additive, nullable, no new table)

New columns on `stock_fundamentals_snapshots`: `forward_pe`, `trailing_pe`, `debt_to_equity_provider_value`,
`details_json`, `details_schema_version`, `last_refresh_attempt_at`, `last_refresh_error`; new index on `fetched_at`.
Existing rows read back NULL until their symbol is refreshed. NULL typed columns mean "provider has no value" only
when `details_schema_version` is set.

NOTE: `0005_stock_universe_listing_index` previously had no `.py` extension, so Alembic never loaded it. It is renamed
to `.py` (idempotent `if_not_exists`), which 0006 requires.
