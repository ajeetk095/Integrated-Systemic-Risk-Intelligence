import numpy as np

from src.models.pca_risk import absorption_ratio, eigen_spectrum, n_components, static_pca
from src.models.systemic_risk import systemic_risk_indicator


def test_n_components():
    assert n_components(10) == 2 and n_components(3) == 1


def test_absorption_ratio_bounds(toy_returns):
    ar = absorption_ratio(toy_returns, window=60).dropna()
    assert len(ar) > 0 and ((ar > 0) & (ar <= 1)).all()


def test_ar_rises_with_common_factor(toy_returns):
    calm = toy_returns.copy()
    stressed = toy_returns.add(toy_returns["A5"] * 3, axis=0)
    assert absorption_ratio(stressed).mean() > absorption_ratio(calm).mean()


def test_eigen_spectrum_sums(toy_returns):
    sp = eigen_spectrum(toy_returns, window=60, step=20)
    ev = sp["explained_variance"].dropna()
    assert np.allclose(ev.sum(axis=1), 1.0)
    assert static_pca(toy_returns)


def test_sri_threshold_excludes_today_when_corrected(sim):
    p = dict(returns=sim.df[sim.asset_cols], credit_spread=sim.df["credit_spread"])
    faithful = systemic_risk_indicator(**p, faithful=True)
    corrected = systemic_risk_indicator(**p, faithful=False)
    assert {"AR", "SRI", "SRI_threshold", "SRI_flag"} <= set(corrected.columns)
    # same SRI values; only the threshold timing differs
    assert np.allclose(faithful["SRI"].dropna(), corrected["SRI"].dropna())
    assert not faithful["SRI_threshold"].equals(corrected["SRI_threshold"])
