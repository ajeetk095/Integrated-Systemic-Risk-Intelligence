import numpy as np
import pandas as pd

from src.models.quantile_regression import (avg_pairwise_correlation, build_regression_data, fit_quantile_models,
                                            incremental_value_test, pinball_loss)


def test_pinball_loss():
    y = np.array([1.0, 2.0]); yh = np.array([1.5, 1.5])
    # tau=0.5 -> half absolute error
    assert np.isclose(pinball_loss(y, yh, 0.5), 0.25)
    assert pinball_loss(y, y, 0.9) == 0


def test_avg_corr_range(toy_returns):
    ac = avg_pairwise_correlation(toy_returns, 60).dropna()
    assert ac.between(-1, 1).all()


def test_fit_quantile_models(sim):
    ac = avg_pairwise_correlation(sim.df[sim.asset_cols], 60)
    mkt = sim.df[sim.asset_cols].mean(axis=1)
    loss = sim.df["quality_spread"].diff(10).shift(-10)
    results, table, data = fit_quantile_models(mkt, ac, loss, quantiles=(0.9, 0.95))
    assert len(results) >= 2 and len(table) > 0 and len(data) > 500
    iv = incremental_value_test(data, tau=0.95)
    assert np.isfinite(list(v for v in iv.values() if isinstance(v, float))).all()
