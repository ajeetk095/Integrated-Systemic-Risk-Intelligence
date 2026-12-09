"""
Component C — DCC-GARCH with funding-stress regimes.

Three layers, kept explicitly separate:

1. NOTEBOOK-EXACT (cell 19): Gaussian GARCH(1,1) per asset by SLSQP MLE,
   then a RiskMetrics EWMA (λ = 0.94) on standardized residuals ("DCC-style"),
   and a threshold funding-regime classifier (TED/funding z + (−xccy) z > 1).
   Regime comparison of average correlation and conditional volatility.
   Note: this is a regime *classification + conditional comparison*, not an
   estimated regime-switching DCC — the notebook's docstring overstates this.

2. EXTENSION — genuine two-step DCC(1,1) (Engle, 2002) estimated by Gaussian
   QMLE on the GARCH standardized residuals with correlation targeting.

3. EXTENSION — funding-regime DCC: the DCC news/persistence parameters switch
   with the OBSERVED funding regime at t−1:
       Q_t = (1−a_s−b_s)·Q̄ + a_s·z_{t−1}z'_{t−1} + b_s·Q_{t−1},  s = regime_{t−1}
   Because the regime is observed (not latent), this is an ordinary
   threshold-DCC estimable by QMLE; a likelihood-ratio test (2 df) against the
   single-regime DCC tells us whether funding stress changes correlation
   dynamics. A latent Markov-switching DCC was judged not defensible on ~4,000
   daily observations of 5 assets within Streamlit Cloud limits.

Caveat: GARCH parameters are estimated on the full sample (as in the notebook),
so conditional volatilities are in-sample fits, not real-time forecasts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize


# ---------------------------------------------------------------- GARCH(1,1)
def fit_univariate_garch(returns: pd.Series):
    """Notebook-exact Gaussian GARCH(1,1) (returns scaled ×100)."""
    r = returns.dropna().astype(float)
    y = r.values * 100.0
    mu0, var0 = float(np.mean(y)), float(np.var(y))

    def path(mu, omega, alpha, beta):
        eps = y - mu
        s2 = np.empty_like(y)
        s2[0] = max(var0, omega / max(1 - alpha - beta, 1e-3))
        for t in range(1, len(y)):
            s2[t] = omega + alpha * eps[t - 1] ** 2 + beta * s2[t - 1]
        return eps, s2

    def nll(theta):
        mu, omega, alpha, beta = theta
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
            return 1e12
        eps, s2 = path(mu, omega, alpha, beta)
        return float(0.5 * np.sum(np.log(2 * np.pi) + np.log(s2) + eps ** 2 / s2))

    x0 = np.array([mu0, max(var0 * 0.05, 1e-8), 0.05, 0.90])
    bounds = [(None, None), (1e-10, None), (1e-8, 0.999), (1e-8, 0.999)]
    cons = {"type": "ineq", "fun": lambda x: 0.999 - x[2] - x[3]}
    opt = minimize(nll, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 300, "ftol": 1e-9})
    theta = opt.x if opt.success else x0
    mu, omega, alpha, beta = theta
    eps, s2 = path(mu, omega, alpha, beta)
    cond_vol = pd.Series(np.sqrt(s2) / 100.0, index=r.index)
    std_resid = pd.Series(eps / np.sqrt(s2), index=r.index)
    res = {"mu": mu, "omega": omega, "alpha": alpha, "beta": beta, "persistence": alpha + beta,
           "half_life_days": np.log(0.5) / np.log(alpha + beta) if 0 < alpha + beta < 1 else np.inf,
           "uncond_vol_ann": np.sqrt(omega / max(1 - alpha - beta, 1e-6) * 252) / 100,
           "converged": bool(opt.success), "neg_loglik": float(nll(theta)), "n_obs": len(y)}
    return res, cond_vol, std_resid


def fit_garch_panel(df: pd.DataFrame, assets: list[str]):
    params, vols, resids = {}, {}, {}
    for a in assets:
        p, cv, sr = fit_univariate_garch(df[a])
        params[a], vols[a], resids[a] = p, cv, sr
    return pd.DataFrame(params).T, pd.DataFrame(vols), pd.DataFrame(resids)


# ------------------------------------------------------- notebook EWMA "DCC"
def dcc_style_ewma_correlation(std_resid: pd.DataFrame, lam: float = 0.94) -> dict:
    vals = std_resid.dropna().values
    dates = std_resid.dropna().index
    n = vals.shape[1]
    Q = np.cov(vals[: min(60, len(vals))], rowvar=False)
    iu = np.triu_indices(n, k=1)
    avg = np.empty(len(vals))
    mats = np.empty((len(vals), n, n))
    for t in range(len(vals)):
        x = vals[t].reshape(-1, 1)
        Q = lam * Q + (1 - lam) * (x @ x.T)
        d = np.sqrt(np.diag(Q))
        d[d == 0] = 1e-8
        R = Q / np.outer(d, d)
        np.fill_diagonal(R, 1.0)
        mats[t] = R
        avg[t] = np.nanmean(R[iu])
    return {"corr_matrices": mats, "dates": dates, "avg_corr": pd.Series(avg, index=dates)}


def funding_stress_regime(funding: pd.Series, xccy: pd.Series, z_window: int = 252, threshold: float = 1.0):
    """Notebook-exact: regime = 1 if z(funding) + z(−xccy) > threshold (trailing z-scores)."""
    def z(s):
        m = s.rolling(z_window, min_periods=z_window // 3).mean()
        sd = s.rolling(z_window, min_periods=z_window // 3).std()
        return (s - m) / sd.replace(0, np.nan)

    composite = z(funding) + z(-xccy)
    regime = (composite > threshold).astype(int)
    return regime, composite


def regime_conditioned_comparison(avg_corr: pd.Series, cond_vols: pd.DataFrame, regime: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"avg_corr": avg_corr})
    df["avg_cond_vol"] = cond_vols.mean(axis=1)
    df["regime"] = regime.reindex(df.index)
    df = df.dropna()
    summary = df.groupby("regime").agg(avg_correlation=("avg_corr", "mean"),
                                       avg_conditional_vol=("avg_cond_vol", "mean"), n_days=("avg_corr", "size"))
    summary.index = summary.index.map({0: "Normal", 1: "Funding Stress"})
    summary["corr_per_vol_unit"] = summary["avg_correlation"] / summary["avg_conditional_vol"]
    return summary


def regime_difference_test(avg_corr: pd.Series, regime: pd.Series, block: int = 20, n_boot: int = 500, seed: int = 11) -> dict:
    """
    Difference in mean correlation between regimes with a moving-block
    bootstrap CI (regimes and correlation are both persistent, so an iid
    t-test would overstate significance).
    """
    d = pd.DataFrame({"c": avg_corr, "r": regime.reindex(avg_corr.index)}).dropna()
    obs = d.loc[d.r == 1, "c"].mean() - d.loc[d.r == 0, "c"].mean()
    rng = np.random.default_rng(seed)
    n = len(d)
    vals = d.values
    diffs = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block, size=n // block + 1)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        s = vals[idx]
        a, b = s[s[:, 1] == 1, 0], s[s[:, 1] == 0, 0]
        if len(a) and len(b):
            diffs.append(a.mean() - b.mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff_stress_minus_normal": float(obs), "ci_low": float(lo), "ci_high": float(hi),
            "block": block, "n_boot": n_boot}


# --------------------------------------------------------- genuine DCC(1,1)
def _dcc_path(z: np.ndarray, Qbar: np.ndarray, a: np.ndarray, b: np.ndarray):
    """a, b are length-T arrays (time-varying when regime-dependent)."""
    T, n = z.shape
    Q = Qbar.copy()
    Rs = np.empty((T, n, n))
    for t in range(T):
        if t > 0:
            zz = z[t - 1][:, None] * z[t - 1][None, :]
            Q = (1 - a[t] - b[t]) * Qbar + a[t] * zz + b[t] * Q
        d = np.sqrt(np.diag(Q))
        Rs[t] = Q / np.outer(d, d)
    return Rs


def _dcc_nll(z, Qbar, a, b) -> float:
    Rs = _dcc_path(z, Qbar, a, b)
    sign, logdet = np.linalg.slogdet(Rs)
    if np.any(sign <= 0):
        return 1e12
    sol = np.linalg.solve(Rs, z[:, :, None])[:, :, 0]
    quad = np.einsum("ij,ij->i", z, sol) - np.einsum("ij,ij->i", z, z)
    return float(0.5 * np.sum(logdet + quad))


def fit_dcc(std_resid: pd.DataFrame, regime: pd.Series | None = None) -> dict:
    """
    QMLE of DCC(1,1). If `regime` (0/1, observed) is given, (a,b) switch with
    regime_{t−1}. Returns parameters, log-likelihood, and the average
    pairwise correlation path.
    """
    zdf = std_resid.dropna()
    z = zdf.values
    T, n = z.shape
    Qbar = np.corrcoef(z, rowvar=False)
    iu = np.triu_indices(n, k=1)

    if regime is None:
        def unpack(th):
            return np.full(T, th[0]), np.full(T, th[1])
        x0, k = np.array([0.02, 0.95]), 2
    else:
        s = regime.reindex(zdf.index).shift(1).fillna(0).astype(int).values

        def unpack(th):
            return np.where(s == 1, th[2], th[0]), np.where(s == 1, th[3], th[1])
        x0, k = np.array([0.02, 0.95, 0.03, 0.94]), 4

    def obj(th):
        if np.any(th < 1e-6):
            return 1e12
        pairs = [(th[0], th[1])] + ([(th[2], th[3])] if k == 4 else [])
        if any(a + b >= 0.999 for a, b in pairs):
            return 1e12
        a, b = unpack(th)
        return _dcc_nll(z, Qbar, a, b)

    opt = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 600 if k == 2 else 1200, "xatol": 1e-5, "fatol": 1e-4})
    th = opt.x
    a, b = unpack(th)
    Rs = _dcc_path(z, Qbar, a, b)
    avg = pd.Series(Rs[:, iu[0], iu[1]].mean(axis=1), index=zdf.index, name="dcc_avg_corr")
    names = ["a", "b"] if k == 2 else ["a_normal", "b_normal", "a_stress", "b_stress"]
    return {"params": dict(zip(names, th)), "loglik": -float(opt.fun), "converged": bool(opt.success),
            "n_params": k, "avg_corr": avg, "Rs": Rs, "dates": zdf.index, "assets": list(zdf.columns)}


def lr_test(restricted: dict, unrestricted: dict) -> dict:
    lr = 2 * (unrestricted["loglik"] - restricted["loglik"])
    df = unrestricted["n_params"] - restricted["n_params"]
    p = float(stats.chi2.sf(max(lr, 0), df))
    return {"LR_stat": float(lr), "df": df, "p_value": p}
