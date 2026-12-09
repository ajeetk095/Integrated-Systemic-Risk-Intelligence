"""Data layer: providers are mocked — no network access in tests."""
import numpy as np
import pandas as pd
import pytest

from src.data import fred_data, market_data
from src.data.credit_data import build_credit_block, build_credit_loss_proxy, trailing_credit_deterioration
from src.data.data_cache import DiskCache
from src.data.data_validation import quality_report, validate_return_matrix
from src.data.providers import DataStatus, ProviderError
from src.utils.validation import ValidationError, validate_date_range, validate_email, validate_tickers


class _Resp:
    def __init__(self, text="", status=200, js=None):
        self.text, self.status_code, self._js = text, status, js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise ProviderError(f"HTTP {self.status_code}")

    def json(self):
        return self._js


def test_fred_csv_parses_missing_markers(monkeypatch, tmp_path):
    monkeypatch.setattr(fred_data, "_cache", DiskCache(tmp_path))
    csv = "observation_date,BAA10Y\n2020-01-02,2.1\n2020-01-03,.\n2020-01-06,2.3\n"
    monkeypatch.setattr(fred_data.requests, "get", lambda *a, **k: _Resp(csv))
    res = fred_data.fetch_fred_series("BAA10Y", "2020-01-01", "2020-01-10", use_cache=False)
    assert res.data.isna().sum() == 1 and res.data.dropna().tolist() == [2.1, 2.3]
    assert res.meta.status == DataStatus.HISTORICAL and "CSV" in res.meta.source


def test_fred_failure_reported_not_fabricated(monkeypatch, tmp_path):
    monkeypatch.setattr(fred_data, "_cache", DiskCache(tmp_path))
    monkeypatch.setattr(fred_data, "with_retry", lambda fn, name, **k: fn())
    monkeypatch.setattr(fred_data.requests, "get", lambda *a, **k: _Resp("", 500))
    df, metas, errors = fred_data.fetch_many(["BAA10Y"], "2020-01-01", "2020-02-01")
    assert df.empty and metas == [] and "BAA10Y" in errors


def test_fred_empty_series_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(fred_data, "_cache", DiskCache(tmp_path))
    monkeypatch.setattr(fred_data, "with_retry", lambda fn, name, **k: fn())
    monkeypatch.setattr(fred_data.requests, "get", lambda *a, **k: _Resp("observation_date,X\n2020-01-02,.\n"))
    with pytest.raises(ProviderError):
        fred_data.fetch_fred_series("X", "2020-01-01", "2020-02-01", use_cache=False)


def test_yahoo_missing_ticker_raises(monkeypatch, tmp_path):
    import types
    monkeypatch.setattr(market_data, "_cache", DiskCache(tmp_path))
    monkeypatch.setattr(market_data, "with_retry", lambda fn, name, **k: fn())
    idx = pd.bdate_range("2019-01-01", periods=400)
    cols = pd.MultiIndex.from_product([["Close"], ["XLF"]])
    fake = types.SimpleNamespace(download=lambda *a, **k: pd.DataFrame(np.ones((400, 1)), index=idx, columns=cols))
    monkeypatch.setitem(__import__("sys").modules, "yfinance", fake)
    with pytest.raises(ProviderError, match="XLK"):
        market_data.fetch_prices(["XLF", "XLK"], "2019-01-01", "2020-12-31", use_cache=False)


def test_cache_roundtrip(tmp_path):
    c = DiskCache(tmp_path)
    df = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.date_range("2020-01-01", periods=2))
    c.set(df, {"source": "x"}, "k", 1)
    got, meta = c.get("k", 1)
    pd.testing.assert_frame_equal(got, df, check_freq=False)
    assert meta["source"] == "x"


def test_credit_block_and_no_lookahead():
    idx = pd.bdate_range("2020-01-01", periods=30)
    fred = pd.DataFrame({"BAA10Y": np.linspace(2, 3, 30), "DBAA": np.linspace(4, 5, 30), "DAAA": np.full(30, 3.0)}, index=idx)
    block, notes = build_credit_block(fred)
    assert {"credit_spread", "quality_spread"} <= set(block.columns) and notes
    q = block["quality_spread"]
    fwd, back = build_credit_loss_proxy(q, 10), trailing_credit_deterioration(q, 10)
    # forward proxy at t uses t+10 (look-ahead); trailing uses only the past
    assert np.isclose(fwd.iloc[0], q.iloc[10] - q.iloc[0])
    assert np.isnan(back.iloc[5]) and np.isclose(back.iloc[10], q.iloc[10] - q.iloc[0])


def test_quality_and_return_validation(sim):
    q = quality_report(sim.df)
    assert len(q) == sim.df.shape[1]
    issues = validate_return_matrix(sim.df[sim.asset_cols])
    assert isinstance(issues, list)
    bad = sim.df[sim.asset_cols].copy()
    bad.iloc[10, 0] = float("nan")
    bad.iloc[20, 1] = 5.0   # a +500% daily log return is implausible and must be reported
    assert len(validate_return_matrix(bad)) > len(issues)


def test_simulated_dataset_is_labelled(sim):
    assert sim.is_simulated and sim.status == DataStatus.SIMULATED
    assert "SIMULATED" in sim.source_label
    assert {"credit_spread", "quality_spread", "funding_spread", "xccy_basis_proxy"} <= set(sim.df.columns)


def test_input_validation():
    with pytest.raises(ValidationError):
        validate_date_range("2020-01-01", "2019-01-01")
    with pytest.raises(ValidationError):
        validate_tickers(["XLF;DROP"])
    with pytest.raises(ValidationError):
        validate_email("not-an-email")
    assert validate_email(" a@b.co ") == "a@b.co"
