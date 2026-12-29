"""Shared test fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _no_intraday_network(monkeypatch):
    """The Market Profile strategy fetches intraday bars from yfinance; tests that run the
    whole technical category must never reach the network (it degrades to "unavailable")."""
    try:
        from app.strategies.set_3_strategies import technical
    except Exception:  # noqa: BLE001 - settings not configured for this test module
        yield
        return
    monkeypatch.setattr(technical, "_fetch_intraday", lambda symbol, interval: None)
    yield


@pytest.fixture(autouse=True)
def _no_live_price_fill(monkeypatch):
    """Universe scans must not reach Yahoo from tests; tests of the fallback override this."""
    from app.scanners import price_fill

    price_fill._memory.clear()
    monkeypatch.setattr(price_fill, "_download_blocking", lambda symbols, start, end: {})
