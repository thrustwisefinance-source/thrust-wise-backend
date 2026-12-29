"""
ETF Holdings & Constituents Explorer: GET /api/etfs/{symbol}?include_holdings=true

Parsing, ticker matching, the provider fallback chain and the endpoint (additive, opt-in,
backward compatible). No network access: providers are faked.
"""

import os

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://u:p@localhost:5432/test")
os.environ.setdefault("EODHD_API_TOKEN", "test")

import asyncio  # noqa: E402

import pytest  # noqa: E402

from app.services import etf_holdings as eh  # noqa: E402
from tests.unit.test_etf_analysis import client, world  # noqa: E402,F401  (reuse the details-endpoint fixtures)

NPORT = b"""<?xml version="1.0" encoding="UTF-8"?>
<edgarSubmission xmlns="http://www.sec.gov/edgar/nport">
 <formData>
  <genInfo><seriesName>Test Index Fund</seriesName><repPdEnd>2026-12-31</repPdEnd><repPdDate>2026-09-30</repPdDate></genInfo>
  <invstOrSecs>
   <invstOrSec><name>Apple Inc</name><title>Apple Inc</title><cusip>037833100</cusip>
     <identifiers><isin value="US0378331005"/></identifiers>
     <balance>1000</balance><units>NS</units><curCd>USD</curCd><valUSD>250000.5</valUSD><pctVal>7.5</pctVal>
     <assetCat>EC</assetCat><invCountry>US</invCountry></invstOrSec>
   <invstOrSec><name>US Treasury Bill</name><title>T-Bill</title><cusip>912796XX</cusip>
     <balance>5000</balance><units>PA</units><curCd>USD</curCd><valUSD>4900</valUSD><pctVal>0.2</pctVal>
     <assetCat>DBT</assetCat><invCountry>US</invCountry></invstOrSec>
   <invstOrSec><name>Mystery Holdings Corp.</name><title>x</title><balance>10</balance><units>NS</units>
     <valUSD>100</valUSD><pctVal>0.01</pctVal><assetCat>EC</assetCat></invstOrSec>
  </invstOrSecs>
 </formData>
</edgarSubmission>"""


def test_parse_nport_reads_every_field():
    p = eh.parse_nport(NPORT)
    assert p["fund_name"] == "Test Index Fund"
    assert p["report_date"] == "2026-09-30"  # portfolio date, not the fiscal year end
    assert len(p["holdings"]) == 3
    a = p["holdings"][0]
    assert a["name"] == "Apple Inc" and a["isin"] == "US0378331005" and a["cusip"] == "037833100"
    assert a["shares_raw"] == 1000 and a["units"] == "NS" and a["market_value"] == 250000.5
    assert a["weight_pct"] == 7.5 and a["asset_category"] == "EC" and a["country"] == "US"


def test_normalise_name_matches_issuer_variants():
    assert eh.normalise_name("Apple Inc.") == eh.normalise_name("APPLE INC")
    assert eh.normalise_name("Johnson &amp; Johnson") == eh.normalise_name("Johnson & Johnson")
    assert eh.normalise_name("Alphabet Inc. Class A") == "alphabet"


def test_finish_maps_the_requested_columns_and_only_reports_real_share_counts():
    built = eh.parse_nport(NPORT)
    for r in built["holdings"]:
        r["symbol"] = "AAPL" if r["name"] == "Apple Inc" else None
    out = eh._finish("VOO", {"status": "ok", "source": "sec_nport", "complete": True,
                             "as_of": built["report_date"], "holdings": built["holdings"], "warnings": []})
    assert out["total_holdings"] == 3 and out["etf_symbol"] == "VOO"
    first = out["holdings"][0]
    assert first["symbol"] == "AAPL" and first["company_name"] == "Apple Inc" and first["weight_pct"] == 7.5
    assert first["shares"] == 1000 and first["market_value"] == 250000.5
    assert first["reporting_date"] == "2026-09-30" and first["etf_name"]
    bill = next(h for h in out["holdings"] if h["company_name"] == "US Treasury Bill")
    assert bill["shares"] is None  # principal amount, not a share count
    assert out["total_weight_pct"] == pytest.approx(7.71)


def test_paginate_keeps_totals():
    payload = {"holdings": list(range(10)), "total_holdings": 10}
    page = eh.paginate(payload, 4, 8)
    assert page["holdings"] == [8, 9] and page["total_holdings"] == 10 and page["has_more"] is False
    assert eh.paginate(payload, 4, 0)["has_more"] is True


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def test_fallback_chain_sec_then_yahoo_then_static_then_unavailable(monkeypatch):
    async def boom(sym):
        raise eh.HoldingsUnavailable("down")

    monkeypatch.setattr(eh, "_from_sec", boom)
    monkeypatch.setattr(eh, "_from_yahoo", boom)
    p = _run(eh._build("SPY"))  # static registry top-10
    assert p["source"] == "static_registry" and p["complete"] is False and p["status"] == "partial"
    assert any("SEC EDGAR N-PORT: down" in w for w in p["warnings"])
    p = _run(eh._build("ZZZZ"))
    assert p["status"] == "unavailable" and p["holdings"] == [] and p["total_holdings"] == 0


def test_unexpected_provider_exception_is_isolated(monkeypatch):
    async def crash(sym):
        raise RuntimeError("kaboom")

    async def yahoo(sym):
        return {"source": "yahoo_finance", "source_url": None, "complete": False, "status": "partial",
                "fund_name": None, "as_of": None, "filing_date": None, "warnings": [],
                "holdings": [{"symbol": "AAPL", "name": "Apple", "weight_pct": 7.0, "units": None}]}

    monkeypatch.setattr(eh, "_from_sec", crash)
    monkeypatch.setattr(eh, "_from_yahoo", yahoo)
    p = _run(eh._build("VOO"))
    assert p["source"] == "yahoo_finance" and p["holdings"][0]["symbol"] == "AAPL"


# ------------------------------------------------------------------ endpoint
def _fake_payload(symbol, n=5):
    rows = [{"etf_symbol": symbol, "etf_name": "Fund", "symbol": f"S{i}", "company_name": f"Co {i}",
             "weight_pct": 10.0 - i, "shares": 100.0 + i, "market_value": 1e6 - i, "reporting_date": "2026-09-30",
             "isin": None, "cusip": None, "asset_category": "EC", "country": "US", "currency": "USD"}
            for i in range(n)]
    return {"status": "ok", "source": "sec_nport", "source_url": "https://www.sec.gov/x", "complete": True,
            "etf_symbol": symbol, "etf_name": "Fund", "as_of": "2026-09-30", "filing_date": "2026-11-28",
            "total_holdings": n, "total_weight_pct": 40.0, "warnings": [], "holdings": rows}


def test_default_response_is_unchanged_and_holdings_are_opt_in(client, monkeypatch):
    async def never(*a, **k):
        raise AssertionError("holdings provider must not be called without include_holdings")

    monkeypatch.setattr(eh, "get_holdings", never)
    d = client.get("/api/etfs/SPY").json()["data"]
    assert "holdings" in d and len(d["holdings"]) > 0
    assert d.get("holdingsExplorer") is None


def test_include_holdings_adds_the_full_list_without_changing_existing_fields(client, monkeypatch):
    async def fake(symbol, refresh=False):
        return _fake_payload(symbol)

    monkeypatch.setattr(eh, "get_holdings", fake)
    base = client.get("/api/etfs/SPY").json()["data"]
    r = client.get("/api/etfs/SPY?include_holdings=true&holdings_limit=3&holdings_offset=1")
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["holdings"] == base["holdings"]  # the existing top-10 field is untouched
    ex = d["holdingsExplorer"]
    assert ex["totalHoldings"] == 5 and ex["returned"] == 3 and ex["limit"] == 3 and ex["offset"] == 1
    assert ex["hasMore"] is True and ex["source"] == "sec_nport" and ex["asOf"] == "2026-09-30"
    row = ex["holdings"][0]
    for f in ("etfSymbol", "etfName", "symbol", "companyName", "weightPct", "shares", "marketValue", "reportingDate"):
        assert f in row, f
    assert row["symbol"] == "S1"


def test_holdings_failure_never_breaks_the_etf_details(client, monkeypatch):
    async def broken(symbol, refresh=False):
        raise RuntimeError("provider exploded")

    monkeypatch.setattr(eh, "get_holdings", broken)
    r = client.get("/api/etfs/SPY?include_holdings=true")
    assert r.status_code == 200
    d = r.json()["data"]
    assert d["holdingsExplorer"]["status"] == "unavailable" and d["holdingsExplorer"]["holdings"] == []
    assert d["symbol"] == "SPY" and d["holdings"]


def test_unknown_etf_is_still_404(client):
    assert client.get("/api/etfs/NOPE?include_holdings=true").status_code == 404
