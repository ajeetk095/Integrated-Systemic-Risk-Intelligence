"""
Component B — Quantile regression of tail credit losses on time-varying correlation.

    CreditLoss_{t→t+h} = β0 + β1·MktRet_t + β2·AvgCorr_t + β3·(MktRet_t × AvgCorr_t) + ε

CreditLoss is the FORWARD h-day change in the quality spread (notebook: HY−IG),
so predictors at t forecast t→t+h: no look-ahead in the regression itself.
AvgCorr_t uses returns t−60..t−1. Estimated at τ ∈ {0.90, 0.95, 0.99}
(notebook cell 13), with a time-ordered 70/30 out-of-sample pinball-loss test.

Diagnostics added: quantile coverage (share of y above the fitted quantile,
should ≈ 1−τ), split by funding regime (normal vs stressed), and residuals.
Caveat: overlapping 10-day targets make residuals serially correlated, so the
default (iid) p-values are optimistic — reported, and flagged in the UI.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

FULL = "credit_loss ~ mkt_return + avg_corr + interaction"
RESTRICTED = "credit_loss ~ mkt_return"


def avg_pairwise_correlation(returns: pd.DataFrame, window: int = 60) -> pd.Series:
    n = returns.shape[1]
    vals = returns.values
    iu = np.triu_indices(n, k=1)
    out = np.full(len(returns), np.nan)
    for i in range(window, len(returns)):
        c = np.corrcoef(vals[i - window: i], rowvar=False)
        out[i] = np.nanmean(c[iu])
    return pd.Series(out, index=returns.index, name="avg_corr")


def build_regression_data(mkt_return: pd.Series, avg_corr: pd.Series, credit_loss: pd.Series) -> pd.DataFrame:
    data = pd.DataFrame({"credit_loss": credit_loss, "mkt_return": mkt_return, "avg_corr": avg_corr}).dropna()
    data["interaction"] = data["mkt_return"] * data["avg_corr"]
    return data


def _fit(formula: str, data: pd.DataFrame, tau: float):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.quantreg(formula, data).fit(q=tau, max_iter=5000, p_tol=1e-8)


def fit_quantile_models(mkt_return, avg_corr, credit_loss, quantiles=(0.90, 0.95, 0.99)):
    data = build_regression_data(mkt_return, avg_corr, credit_loss)
    results, rows = {}, []
    for tau in quantiles:
        res = _fit(FULL, data, tau)
        results[tau] = res
        rows.append({
            "quantile": tau, "intercept": res.params["Intercept"], "b_mkt_return": res.params["mkt_return"],
            "b_avg_corr": res.params["avg_corr"], "b_interaction": res.params["interaction"],
            "p_avg_corr": res.pvalues.get("avg_corr", np.nan), "p_interaction": res.pvalues.get("interaction", np.nan),
            "pseudo_r2": getattr(res, "prsquared", np.nan), "n_obs": int(res.nobs),
        })
    return results, pd.DataFrame(rows).set_index("quantile"), data


def pinball_loss(y, yhat, tau: float) -> float:
    e = np.asarray(y) - np.asarray(yhat)
    return float(np.mean(np.maximum(tau * e, (tau - 1) * e)))


def incremental_value_test(data: pd.DataFrame, tau: float = 0.95, train_frac: float = 0.70) -> dict:
    n = len(data)
    split = max(int(n * train_frac), 100)
    train, test = data.iloc[:split], data.iloc[split:]
    r = _fit(RESTRICTED, train, tau)
    f = _fit(FULL, train, tau)
    y = test["credit_loss"]
    lr, lf = pinball_loss(y, r.predict(test), tau), pinball_loss(y, f.predict(test), tau)
    return {"quantile": tau, "pinball_loss_restricted_oos": lr, "pinball_loss_full_oos": lf,
            "pct_improvement_oos": 100 * (lr - lf) / lr if lr else np.nan,
            "train_obs": len(train), "test_obs": len(test),
            "train_end": str(train.index[-1].date()), "test_start": str(test.index[0].date())}


def coverage_diagnostics(results: dict, data: pd.DataFrame, regime: pd.Series | None = None) -> pd.DataFrame:
    """Empirical exceedance rate vs nominal 1−τ, overall and by funding regime."""
    rows = []
    reg = regime.reindex(data.index) if regime is not None else None
    for tau, res in results.items():
        pred = res.predict(data)
        exceed = data["credit_loss"] > pred
        row = {"quantile": tau, "nominal_exceedance": 1 - tau, "exceedance_all": float(exceed.mean())}
        if reg is not None:
            for lab, val in (("normal", 0), ("funding_stress", 1)):
                m = reg == val
                row[f"exceedance_{lab}"] = float(exceed[m].mean()) if m.any() else np.nan
                row[f"n_{lab}"] = int(m.sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("quantile")


def regime_split_fit(data: pd.DataFrame, regime: pd.Series, tau: float = 0.95) -> pd.DataFrame:
    """Re-estimate the full model separately on normal and funding-stress days."""
    reg = regime.reindex(data.index)
    rows = []
    for lab, val in (("Normal", 0), ("Funding stress", 1)):
        sub = data[reg == val]
        if len(sub) < 150:
            rows.append({"regime": lab, "n_obs": len(sub), "note": "too few observations"})
            continue
        res = _fit(FULL, sub, tau)
        rows.append({"regime": lab, "n_obs": len(sub), **{f"b_{k}": v for k, v in res.params.items()},
                     "p_avg_corr": res.pvalues.get("avg_corr"), "p_interaction": res.pvalues.get("interaction")})
    return pd.DataFrame(rows).set_index("regime")
