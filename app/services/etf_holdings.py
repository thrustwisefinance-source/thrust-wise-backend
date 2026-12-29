"""
ETF holdings & constituents explorer.

Primary source: the fund's most recent SEC EDGAR **N-PORT** filing (form NPORT-P) - the
complete, official portfolio listing every US-registered ETF/mutual fund must file. It is a
public, free, documented SEC service (no scraping of issuer web pages):

    https://www.sec.gov/files/company_tickers_mf.json     ticker -> (CIK, series id)
    https://www.sec.gov/files/company_tickers.json        ticker -> CIK (single-series trusts, e.g. SPY)
    https://www.sec.gov/cgi-bin/browse-edgar?...type=NPORT-P&output=atom   latest filing
    <filing directory>/primary_doc.xml                    the holdings

N-PORT carries NO ticker symbols, so each holding's underlying ticker is resolved from the SEC
company list by normalised issuer name and, for the remainder, OpenFIGI by ISIN (bounded; what
cannot be resolved keeps ``symbol = null`` but still has its name / ISIN / CUSIP).

Graceful degradation (``source`` / ``complete`` / ``warnings`` always say which one applied):
    SEC N-PORT (complete)  ->  Yahoo Finance top holdings (partial)  ->  static registry top-10
    (partial)  ->  ``status = "unavailable"`` with a reason. Nothing is ever fabricated.

Limitations: N-PORT is public quarterly with a lag (the reporting date is returned as
``asOf``); funds that hold no securities (e.g. physical-gold trusts) file no N-PORT.
"""

from __future__ import annotations

import asyncio
import datetime
import html
import logging
import re
import time
from typing import Any

import httpx
from lxml import etree

from app.config import settings
from app.constants import ETF_HOLDINGS, ETF_REGISTRY
from app.services import cache

logger = logging.getLogger(__name__)

SEC_MF_TICKERS_URL = "https://www.sec.gov/files/company_tickers_mf.json"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_BROWSE_URL = "https://www.sec.gov/cgi-bin/browse-edgar"
OPENFIGI_URL = "https://api.openfigi.com/v3/mapping"
NPORT_NS = {"n": "http://www.sec.gov/edgar/nport"}
HTTP_TIMEOUT = 30.0
HOLDINGS_CACHE_TTL_SECONDS = 24 * 3600
LOOKUP_CACHE_TTL_SECONDS = 7 * 24 * 3600
# OpenFIGI without an API key allows 25 requests/minute and 10 identifiers per request:
# bound the work per ETF so one holdings request can never exhaust it.
OPENFIGI_MAX_REQUESTS = 8
OPENFIGI_BATCH = 10
MAX_XML_BYTES = 60 * 1024 * 1024
BUILD_BUDGET_SECONDS = 90.0

_build_locks: dict[str, asyncio.Lock] = {}
_memory: dict[str, tuple[float, Any]] = {}  # small in-process fallback when Redis is unavailable


class HoldingsUnavailable(Exception):
    """A provider could not supply holdings (message is client-safe)."""


def _user_agent() -> str:
    return getattr(settings, "sec_edgar_user_agent", "") or "ThrustwiseFinance/1.0 (ETF holdings explorer)"


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=HTTP_TIMEOUT, follow_redirects=True,
        headers={"User-Agent": _user_agent(), "Accept-Encoding": "gzip, deflate"},
    )


async def _get(client: httpx.AsyncClient, url: str, **params) -> httpx.Response:
    last: Exception | None = None
    for attempt in range(3):
        try:
            r = await client.get(url, params=params or None)
            if r.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError("retryable", request=r.request, response=r)
            r.raise_for_status()
            return r
        except Exception as exc:  # noqa: BLE001
            last = exc
            await asyncio.sleep(0.6 * (attempt + 1))
    raise HoldingsUnavailable(f"SEC EDGAR request failed ({type(last).__name__}).") from last


# ---------------------------------------------------------------------------
# Lookup tables (cached for a week)
# ---------------------------------------------------------------------------


async def _cached_lookup(key: str, loader) -> Any:
    hit = _memory.get(key)
    if hit and time.monotonic() - hit[0] < 3600:
        return hit[1]
    value = await cache.get_json(key)
    if value is None:
        value = await loader()
        await cache.set_json(key, value, ttl=LOOKUP_CACHE_TTL_SECONDS)
    _memory[key] = (time.monotonic(), value)
    return value


async def _load_mf_index() -> dict[str, dict]:
    async with _client() as c:
        data = (await _get(c, SEC_MF_TICKERS_URL)).json()
    fields = data.get("fields", [])
    out: dict[str, dict] = {}
    for row in data.get("data", []):
        rec = dict(zip(fields, row))
        sym = str(rec.get("symbol") or "").upper()
        if sym and sym not in out:
            out[sym] = {"cik": rec.get("cik"), "series_id": rec.get("seriesId")}
    return out


async def _load_company_index() -> dict[str, Any]:
    """{'by_ticker': {TICKER: cik}, 'names': [[normalised name, TICKER], ...]} (SEC order)."""
    async with _client() as c:
        data = (await _get(c, SEC_TICKERS_URL)).json()
    by_ticker: dict[str, int] = {}
    names: list[list[str]] = []
    for rec in data.values():
        t = str(rec.get("ticker") or "").upper()
        if not t:
            continue
        by_ticker.setdefault(t, rec.get("cik_str"))
        names.append([normalise_name(rec.get("title") or ""), t])
    return {"by_ticker": by_ticker, "names": names}


_DROP = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "llc", "lp",
    "sa", "nv", "ag", "the", "cl", "class", "a", "b", "c", "ordinary", "shares", "common", "stock", "new",
    "de", "adr", "ads", "holdings", "holding",
}


def normalise_name(name: str) -> str:
    s = html.unescape(name or "").lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    toks = [t for t in s.split() if t not in _DROP]
    return " ".join(toks)


# ---------------------------------------------------------------------------
# SEC N-PORT
# ---------------------------------------------------------------------------


async def _resolve_fund(symbol: str) -> dict:
    mf = await _cached_lookup("tw:v1:sec:mf_index", _load_mf_index)
    if symbol in mf:
        return {"cik": mf[symbol]["cik"], "series_id": mf[symbol]["series_id"]}
    comp = await _cached_lookup("tw:v1:sec:company_index", _load_company_index)
    cik = comp["by_ticker"].get(symbol)
    if cik:
        return {"cik": cik, "series_id": None}
    raise HoldingsUnavailable(f"{symbol} is not listed in the SEC fund / company ticker files.")


async def _latest_nport_url(client: httpx.AsyncClient, fund: dict) -> tuple[str, str | None]:
    key = fund["series_id"] or fund["cik"]
    r = await _get(
        client, SEC_BROWSE_URL, action="getcompany", CIK=key, type="NPORT-P", dateb="", owner="include",
        count=10, output="atom",
    )
    m = re.search(r"<filing-href>([^<]+)</filing-href>", r.text)
    if not m:
        raise HoldingsUnavailable("The fund has no N-PORT filing on SEC EDGAR (it may hold no securities).")
    d = re.search(r"<filing-date>([^<]+)</filing-date>", r.text)
    href = html.unescape(m.group(1))
    return href.rsplit("/", 1)[0] + "/primary_doc.xml", (d.group(1) if d else None)


def _text(node, path: str) -> str | None:
    el = node.find(path, NPORT_NS)
    return el.text.strip() if el is not None and el.text and el.text.strip() else None


def _num(v: str | None) -> float | None:
    try:
        f = float(v) if v is not None else None
    except ValueError:
        return None
    return f if f is not None and f == f and abs(f) != float("inf") else None


def parse_nport(xml_bytes: bytes) -> dict:
    """primary_doc.xml -> {'fund_name', 'report_date', 'holdings': [raw rows]}."""
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)
    root = etree.fromstring(xml_bytes, parser)
    fund_name = _text(root, ".//n:genInfo/n:seriesName")
    # repPdDate = the date the portfolio is as of; repPdEnd is the fund's fiscal year end.
    report_date = _text(root, ".//n:genInfo/n:repPdDate") or _text(root, ".//n:genInfo/n:repPdEnd")
    rows = []
    for inv in root.iterfind(".//n:invstOrSecs/n:invstOrSec", NPORT_NS):
        isin_el = inv.find("n:identifiers/n:isin", NPORT_NS)
        rows.append({
            "name": _text(inv, "n:name"),
            "title": _text(inv, "n:title"),
            "cusip": _text(inv, "n:cusip"),
            "isin": isin_el.get("value") if isin_el is not None else None,
            "shares_raw": _num(_text(inv, "n:balance")),
            "units": _text(inv, "n:units"),
            "market_value": _num(_text(inv, "n:valUSD")),
            "weight_pct": _num(_text(inv, "n:pctVal")),
            "asset_category": _text(inv, "n:assetCat"),
            "country": _text(inv, "n:invCountry"),
            "currency": _text(inv, "n:curCd"),
        })
    return {"fund_name": fund_name, "report_date": report_date, "holdings": rows}


async def _openfigi_tickers(isins: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    batches = [isins[i:i + OPENFIGI_BATCH] for i in range(0, len(isins), OPENFIGI_BATCH)]
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT, headers={"User-Agent": _user_agent()}) as c:
        for batch in batches[:OPENFIGI_MAX_REQUESTS]:
            try:
                r = await c.post(
                    OPENFIGI_URL,
                    json=[{"idType": "ID_ISIN", "idValue": i, "exchCode": "US"} for i in batch],
                )
                if r.status_code != 200:
                    break  # rate-limited or down: keep what we have
                for isin, item in zip(batch, r.json()):
                    data = (item or {}).get("data") or []
                    if data and data[0].get("ticker"):
                        out[isin] = str(data[0]["ticker"]).upper()
            except Exception:  # noqa: BLE001
                logger.warning("OpenFIGI lookup failed", exc_info=True)
                break
    return out


async def _attach_tickers(rows: list[dict]) -> int:
    """Fill ``symbol`` on each row; returns how many remain unresolved."""
    comp = await _cached_lookup("tw:v1:sec:company_index", _load_company_index)
    name_to_ticker: dict[str, str] = {}
    for n, t in comp["names"]:
        if n:
            name_to_ticker.setdefault(n, t)
    for r in rows:
        r["symbol"] = None
        if r["asset_category"] and r["asset_category"] not in ("EC", "EP"):
            continue  # only equities map to a stock ticker (cash, futures, bonds do not)
        r["symbol"] = name_to_ticker.get(normalise_name(r["name"] or ""))
    todo = sorted(
        (r for r in rows if r["symbol"] is None and r["isin"] and r["asset_category"] in ("EC", "EP")),
        key=lambda r: -(r["weight_pct"] or 0),
    )
    if todo:
        figi = await _openfigi_tickers([r["isin"] for r in todo])
        for r in todo:
            r["symbol"] = figi.get(r["isin"])
    return sum(1 for r in rows if r["symbol"] is None and r["asset_category"] in ("EC", "EP"))


async def _from_sec(symbol: str) -> dict:
    fund = await _resolve_fund(symbol)
    async with _client() as c:
        doc_url, filing_date = await _latest_nport_url(c, fund)
        r = await _get(c, doc_url)
    if len(r.content) > MAX_XML_BYTES:
        raise HoldingsUnavailable("The N-PORT filing is larger than the supported size.")
    try:
        parsed = await asyncio.to_thread(parse_nport, r.content)
    except Exception as exc:  # noqa: BLE001
        raise HoldingsUnavailable("The N-PORT filing could not be parsed.") from exc
    if not parsed["holdings"]:
        raise HoldingsUnavailable("The N-PORT filing lists no holdings.")
    unresolved = await _attach_tickers(parsed["holdings"])
    warnings = [
        "N-PORT filings are public quarterly with a lag; `asOf` is the fund's reporting date.",
        "N-PORT carries no tickers: `symbol` is matched by issuer name / ISIN and may be null.",
    ]
    if unresolved:
        warnings.append(f"{unresolved} equity holding(s) could not be mapped to a ticker symbol (symbol = null).")
    return {
        "source": "sec_nport", "source_url": doc_url, "complete": True, "status": "ok",
        "fund_name": parsed["fund_name"], "as_of": parsed["report_date"], "filing_date": filing_date,
        "holdings": parsed["holdings"], "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Fallbacks
# ---------------------------------------------------------------------------


async def _from_yahoo(symbol: str) -> dict:
    def run():
        import yfinance as yf

        df = yf.Ticker(symbol).funds_data.top_holdings
        return df

    try:
        df = await asyncio.wait_for(asyncio.to_thread(run), timeout=20)
    except Exception as exc:  # noqa: BLE001
        raise HoldingsUnavailable("Yahoo Finance holdings are unavailable.") from exc
    if df is None or len(df) == 0:
        raise HoldingsUnavailable("Yahoo Finance returned no holdings.")
    rows = []
    for sym, rec in df.iterrows():
        w = _num(str(rec.get("Holding Percent")))
        rows.append({
            "symbol": str(sym).upper() if sym else None, "name": rec.get("Name"), "title": None,
            "cusip": None, "isin": None, "shares_raw": None, "units": None, "market_value": None,
            "weight_pct": round(w * 100, 4) if w is not None else None,
            "asset_category": None, "country": None, "currency": None,
        })
    return {
        "source": "yahoo_finance", "source_url": None, "complete": False, "status": "partial",
        "fund_name": None, "as_of": None, "filing_date": None, "holdings": rows,
        "warnings": ["Only the provider's top holdings are available (not the full portfolio)."],
    }


def _from_static(symbol: str) -> dict:
    items = ETF_HOLDINGS.get(symbol)
    if not items:
        raise HoldingsUnavailable("No holdings source is available for this ETF.")
    rows = [{
        "symbol": None, "name": h["name"], "title": None, "cusip": None, "isin": None, "shares_raw": None,
        "units": None, "market_value": None, "weight_pct": float(h["weight"]), "asset_category": None,
        "country": None, "currency": None,
    } for h in items]
    return {
        "source": "static_registry", "source_url": None, "complete": False, "status": "partial",
        "fund_name": None, "as_of": None, "filing_date": None, "holdings": rows,
        "warnings": ["Static reference top holdings (approximate, may be out of date); not the live portfolio."],
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _finish(symbol: str, built: dict) -> dict:
    meta = ETF_REGISTRY.get(symbol)
    etf_name = getattr(meta, "name", None) or built.get("fund_name")
    out_rows = []
    for r in built["holdings"]:
        units = r.get("units")
        out_rows.append({
            "etf_symbol": symbol,
            "etf_name": etf_name,
            "symbol": r.get("symbol"),
            "company_name": r.get("name"),
            "weight_pct": r.get("weight_pct"),
            "shares": r.get("shares_raw") if units == "NS" else None,
            "market_value": r.get("market_value"),
            "reporting_date": built.get("as_of"),
            "isin": r.get("isin"), "cusip": r.get("cusip"),
            "asset_category": r.get("asset_category"), "country": r.get("country"),
            "currency": r.get("currency"),
        })
    out_rows.sort(key=lambda x: (-(x["weight_pct"] if x["weight_pct"] is not None else -1e9), x["company_name"] or ""))
    weights = [x["weight_pct"] for x in out_rows if x["weight_pct"] is not None]
    return {
        "status": built["status"], "source": built["source"], "source_url": built.get("source_url"),
        "complete": built["complete"], "etf_symbol": symbol, "etf_name": etf_name,
        "as_of": built.get("as_of"), "filing_date": built.get("filing_date"),
        "total_holdings": len(out_rows), "total_weight_pct": round(sum(weights), 4) if weights else None,
        "warnings": built.get("warnings", []), "holdings": out_rows,
    }


def unavailable_payload(symbol: str, reason: str) -> dict:
    meta = ETF_REGISTRY.get(symbol)
    return {
        "status": "unavailable", "source": None, "source_url": None, "complete": False,
        "etf_symbol": symbol, "etf_name": getattr(meta, "name", None), "as_of": None, "filing_date": None,
        "total_holdings": 0, "total_weight_pct": None, "warnings": [reason], "holdings": [],
    }


async def _build(symbol: str) -> dict:
    notes: list[str] = []
    for label, fn in (("SEC EDGAR N-PORT", _from_sec), ("Yahoo Finance", _from_yahoo)):
        try:
            built = await asyncio.wait_for(fn(symbol), timeout=BUILD_BUDGET_SECONDS)
            built["warnings"] = notes + built["warnings"]
            return _finish(symbol, built)
        except HoldingsUnavailable as exc:
            notes.append(f"{label}: {exc}")
        except Exception as exc:  # noqa: BLE001 - a provider failure must never break the ETF page
            logger.warning("Holdings provider %s failed for %s", label, symbol, exc_info=True)
            notes.append(f"{label}: unavailable ({type(exc).__name__}).")
    try:
        built = _from_static(symbol)
        built["warnings"] = notes + built["warnings"]
        return _finish(symbol, built)
    except HoldingsUnavailable as exc:
        notes.append(str(exc))
    return unavailable_payload(symbol, " ".join(notes))


async def get_holdings(symbol: str, *, refresh: bool = False) -> dict:
    """Full holdings payload for ``symbol`` (24h cached; one in-flight build per ETF)."""
    symbol = symbol.upper()
    key = f"tw:v1:holdings:{symbol}"
    if not refresh:
        cached = await cache.get_json(key)
        if cached is not None:
            return cached
    lock = _build_locks.setdefault(symbol, asyncio.Lock())
    async with lock:
        if not refresh:
            cached = await cache.get_json(key)
            if cached is not None:
                return cached
        payload = await _build(symbol)
        payload["data_updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if payload["status"] != "unavailable":
            ttl = HOLDINGS_CACHE_TTL_SECONDS if payload["complete"] else 3600
            await cache.set_json(key, payload, ttl=ttl)
        return payload


def paginate(payload: dict, limit: int, offset: int) -> dict:
    """Slice the holdings list without touching totals."""
    out = dict(payload)
    page = payload["holdings"][offset: offset + limit]
    out["holdings"] = page
    out["returned"] = len(page)
    out["limit"] = limit
    out["offset"] = offset
    out["has_more"] = offset + len(page) < payload["total_holdings"]
    return out
