"""Connector tests use mocked HTTP only — they verify parsing, error handling and key hygiene,
NOT that the vendors' live APIs accept your keys."""
import pandas as pd
import pytest

from src.data import extra_providers as xp
from src.data.data_cache import DiskCache
from src.data.providers import ProviderError

KEY = "SUPERSECRETKEY123"


class R:
    def __init__(self, js=None, status=200, headers=None):
        self._js, self.status_code, self.headers = js, status, headers or {}

    def json(self):
        return self._js


@pytest.fixture(autouse=True)
def _iso(monkeypatch, tmp_path):
    monkeypatch.setattr(xp, "_cache", DiskCache(tmp_path))
    for env in xp.KEYS.values():
        monkeypatch.setenv(env, KEY)


def test_key_status_hides_value(monkeypatch):
    st = xp.key_status()
    assert all(st.values()) and KEY not in str(st)
    monkeypatch.delenv("EIA_API_KEY")
    assert xp.key_status()["EIA"] is False


def test_missing_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("POLYGON_API_KEY")
    with pytest.raises(ProviderError, match="POLYGON_API_KEY"):
        xp.fetch_polygon_daily("SPY", "2024-01-01", "2024-02-01", use_cache=False)


def test_eia_parse_and_header_auth(monkeypatch):
    seen = {}

    def fake(url, params=None, headers=None, timeout=None):
        seen.update(params=params, headers=headers, url=url)
        return R({"response": {"data": [{"period": "2024-01-02", "value": "70.5"}, {"period": "2024-01-03", "value": "71.0"}]}})
    monkeypatch.setattr(xp.requests, "get", fake)
    r = xp.fetch_eia_spot("RWTC", "2024-01-01", "2024-01-10", use_cache=False)
    assert r.data.tolist() == [70.5, 71.0] and r.meta.identifier == "RWTC"
    assert KEY not in str(seen["params"]) and seen["headers"]["X-Api-Key"] == KEY


def test_alphavantage_quota_message_is_error(monkeypatch):
    monkeypatch.setattr(xp.requests, "get", lambda *a, **k: R({"Information": f"Rate limit apikey={KEY} exceeded"}))
    with pytest.raises(ProviderError) as e:
        xp.fetch_alphavantage_daily("SPY", use_cache=False)
    assert KEY not in str(e.value)


def test_alphavantage_parse(monkeypatch):
    js = {"Time Series (Daily)": {"2024-01-03": {"4. close": "101.5"}, "2024-01-02": {"4. close": "100.0"}}}
    monkeypatch.setattr(xp.requests, "get", lambda *a, **k: R(js))
    r = xp.fetch_alphavantage_daily("SPY", use_cache=False)
    assert r.data.tolist() == [100.0, 101.5] and "unadjusted" in r.meta.name


def test_fmp_parse_and_error_object(monkeypatch):
    rows = [{"symbol": "SPY", "date": "2024-01-02", "price": 470.0, "volume": 1}, {"symbol": "SPY", "date": "2024-01-03", "price": 468.0, "volume": 1}]
    monkeypatch.setattr(xp.requests, "get", lambda *a, **k: R(rows))
    assert xp.fetch_fmp_eod("SPY", "2024-01-01", "2024-01-05", use_cache=False).data.tolist() == [470.0, 468.0]
    monkeypatch.setattr(xp.requests, "get", lambda *a, **k: R({"Error Message": "Invalid API KEY."}))
    with pytest.raises(ProviderError):
        xp.fetch_fmp_eod("SPY", "2024-01-01", "2024-01-05", use_cache=False)


def test_polygon_parse(monkeypatch):
    js = {"status": "OK", "results": [{"t": 1704153600000, "c": 10.0}, {"t": 1704240000000, "c": 11.0}]}
    monkeypatch.setattr(xp.requests, "get", lambda *a, **k: R(js))
    r = xp.fetch_polygon_daily("SPY", "2024-01-01", "2024-01-05", use_cache=False)
    assert r.data.tolist() == [10.0, 11.0] and r.data.index[0] == pd.Timestamp("2024-01-02")


def test_oilprice_latest_flags_stale(monkeypatch):
    js = {"data": {"prices": [{"code": "WTI_USD", "price": 68.5, "currency": "USD", "unit": "barrel", "data_status": "stale"}]}}
    monkeypatch.setattr(xp.requests, "get", lambda *a, **k: R(js))
    q = xp.fetch_oilprice_latest(["WTI_USD"])
    assert q.loc[0, "data_status"] == "stale"


def test_oilprice_history_paywall_message(monkeypatch):
    monkeypatch.setattr(xp.requests, "get", lambda *a, **k: R({}, status=402))
    with pytest.raises(ProviderError, match="paid plan"):
        xp.fetch_oilprice_history("WTI_USD", "2024-01-01", "2024-02-01", use_cache=False)


def test_network_error_never_leaks_key(monkeypatch):
    def boom(*a, **k):
        raise xp.requests.ConnectionError(f"https://x/?apikey={KEY} refused")
    monkeypatch.setattr(xp.requests, "get", boom)
    with pytest.raises(ProviderError) as e:
        xp.fetch_fmp_eod("SPY", "2024-01-01", "2024-02-01", use_cache=False)
    assert KEY not in str(e.value)


def test_auth_error_not_retried(monkeypatch):
    calls = []
    monkeypatch.setattr(xp.requests, "get", lambda *a, **k: calls.append(1) or R({}, status=401))
    with pytest.raises(ProviderError):
        xp.fetch_polygon_daily("SPY", "2024-01-01", "2024-02-01", use_cache=False)
    assert len(calls) == 1
