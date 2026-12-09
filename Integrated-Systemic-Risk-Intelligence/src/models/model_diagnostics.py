"""Statistical diagnostics shared across models (stationarity, normality, autocorrelation)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller


def adf_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c].dropna()
        if len(s) < 50 or s.std() == 0:
            continue
        stat, p, lags, nobs, *_ = adfuller(s, autolag="AIC")
        rows.append({"series": c, "ADF_stat": stat, "p_value": p, "lags": lags, "n_obs": nobs,
                     "stationary_5pct": p < 0.05})
    return pd.DataFrame(rows).set_index("series")


def distribution_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c].dropna()
        jb = stats.jarque_bera(s)
        rows.append({"series": c, "mean": s.mean(), "std": s.std(), "skew": stats.skew(s),
                     "excess_kurtosis": stats.kurtosis(s), "JB_stat": jb.statistic, "JB_p": jb.pvalue})
    return pd.DataFrame(rows).set_index("series")


def garch_residual_tests(std_resid: pd.DataFrame, lags: int = 10) -> pd.DataFrame:
    """Standardized residuals should have no remaining ARCH effects if GARCH(1,1) is adequate."""
    rows = []
    for c in std_resid.columns:
        z = std_resid[c].dropna()
        lb = acorr_ljungbox(z ** 2, lags=[lags], return_df=True).iloc[0]
        arch = het_arch(z, nlags=lags)
        rows.append({"asset": c, f"LjungBox_z2_Q({lags})": lb["lb_stat"], "LB_p": lb["lb_pvalue"],
                     "ARCH_LM": arch[0], "ARCH_p": arch[1], "kurtosis_z": stats.kurtosis(z) + 3,
                     "JB_p": stats.jarque_bera(z).pvalue})
    return pd.DataFrame(rows).set_index("asset")


def summarize_pvalue(p: float) -> str:
    if p is None or np.isnan(p):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"
