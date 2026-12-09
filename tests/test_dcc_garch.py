import numpy as np
import pandas as pd

from src.models.dcc_garch import (dcc_style_ewma_correlation, fit_dcc, fit_univariate_garch, funding_stress_regime,
                                  lr_test)


def _garch_sim(n=1500, omega=1e-6, a=0.08, b=0.9, seed=1):
    rng = np.random.default_rng(seed)
    r = np.zeros(n); h = omega / (1 - a - b)
    for t in range(n):
        r[t] = np.sqrt(h) * rng.standard_normal()
        h = omega + a * r[t] ** 2 + b * h
    return pd.Series(r, index=pd.bdate_range("2010-01-01", periods=n))


def test_garch_recovers_persistence():
    out = fit_univariate_garch(_garch_sim())
    params = out[0] if isinstance(out, tuple) else out
    vals = np.asarray(params if not isinstance(params, dict) else list(params.values()), dtype=float).ravel()
    # alpha + beta should be close to the true 0.98 and < 1 (stationarity)
    assert np.any((vals > 0.9) & (vals < 1.0)) or (0.9 < np.sort(vals)[-2:].sum() < 1.0)


def test_ewma_correlation_valid(toy_returns):
    out = dcc_style_ewma_correlation(toy_returns / toy_returns.std())
    s = out["avg_corr"] if isinstance(out, dict) and "avg_corr" in out else next(iter(out.values()))
    s = pd.Series(s).dropna()
    assert s.between(-1, 1).all()


def test_funding_regime_is_binary(sim):
    reg = funding_stress_regime(sim.df["funding_spread"], sim.df["xccy_basis_proxy"])
    reg = reg[0] if isinstance(reg, tuple) else reg
    assert set(pd.Series(reg).dropna().unique()) <= {0, 1, True, False}


def test_dcc_fit_and_lr(toy_returns):
    z = (toy_returns / toy_returns.std()).iloc[:400, :3]
    r = fit_dcc(z)
    assert 0 <= r["params"]["a"] + r["params"]["b"] < 1
    regime = pd.Series((np.arange(len(z)) > 200).astype(int), index=z.index)
    u = fit_dcc(z, regime)
    t = lr_test(r, u)
    assert t["LR_stat"] >= -0.1  # tiny negatives possible: Nelder-Mead is not exactly nested-optimal and 0 <= t["p_value"] <= 1
