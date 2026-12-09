import pytest

from src.models.bootstrap_correlation import block_bootstrap_avg_corr_ci


def test_ci_contains_observed(toy_returns):
    r = block_bootstrap_avg_corr_ci(toy_returns.iloc[:120], n_boot=200, block_size=5, seed=1)
    assert r["ci_low"] <= r["observed"] <= r["ci_high"]


def test_reproducible_with_seed(toy_returns):
    a = block_bootstrap_avg_corr_ci(toy_returns.iloc[:120], n_boot=100, seed=3)
    b = block_bootstrap_avg_corr_ci(toy_returns.iloc[:120], n_boot=100, seed=3)
    assert a == b


def test_too_small_window_raises(toy_returns):
    with pytest.raises(ValueError):
        block_bootstrap_avg_corr_ci(toy_returns.iloc[:6], block_size=5)
