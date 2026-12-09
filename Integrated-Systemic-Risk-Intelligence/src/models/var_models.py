"""
Traditional VaR benchmark and VaR backtesting.

Notebook-exact (cell 23): rolling 250-day historical VaR (99%) on the
equal-weighted market return; flag = realised return below −VaR.
AUDIT F2: the notebook's window includes day t, so the threshold already
"knows" today's return. With faithful=False the VaR is lagged one day.

Backtests: Kupiec (1995) proportion-of-failures, Christoffersen (1998)
independence and conditional coverage, Basel traffic-light zone (250 days).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def historical_var(mkt_return: pd.Series, window: int = 250, conf: float = 0.99, faithful: bool = True) -> pd.Series:
    v = -mkt_return.rolling(window, min_periods=window // 2).quantile(1 - conf)
    return v if faithful else v.shift(1)


def traditional_var_signal(mkt_return: pd.Series, window: int = 250, conf: float = 0.99, faithful: bool = True) -> pd.Series:
    var_level = historical_var(mkt_return, window, conf, faithful)
    return (mkt_return < -var_level).fillna(False).astype(bool)


def parametric_var(mkt_return: pd.Series, window: int = 250, conf: float = 0.99) -> pd.Series:
    """Gaussian VaR from trailing mean/std, lagged (point-in-time)."""
    r = mkt_return.rolling(window, min_periods=window // 2)
    return (-(r.mean() + stats.norm.ppf(1 - conf) * r.std())).shift(1)


def stressed_var(mkt_return: pd.Series, stress_start: str, stress_end: str, conf: float = 0.99) -> float:
    """Basel 2.5-style stressed VaR: historical VaR calibrated on a fixed stress period."""
    return float(-mkt_return.loc[stress_start:stress_end].quantile(1 - conf))


def kupiec_pof(breaches: pd.Series, conf: float) -> dict:
    b = breaches.dropna().astype(int)
    n, x = len(b), int(b.sum())
    p = 1 - conf
    if n == 0:
        return {"n": 0, "breaches": 0, "LR_pof": np.nan, "p_value": np.nan}
    phat = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = ((n - x) * np.log(1 - phat) if phat < 1 else 0) + (x * np.log(phat) if x > 0 else 0)
    lr = -2 * (ll0 - ll1)
    return {"n": n, "breaches": x, "expected": n * p, "breach_rate": phat, "LR_pof": lr,
            "p_value": float(stats.chi2.sf(lr, 1))}


def christoffersen(breaches: pd.Series) -> dict:
    b = breaches.dropna().astype(int).values
    if len(b) < 3:
        return {"LR_ind": np.nan, "p_value_ind": np.nan}
    prev, cur = b[:-1], b[1:]
    n00 = int(((prev == 0) & (cur == 0)).sum()); n01 = int(((prev == 0) & (cur == 1)).sum())
    n10 = int(((prev == 1) & (cur == 0)).sum()); n11 = int(((prev == 1) & (cur == 1)).sum())
    pi0 = n01 / max(n00 + n01, 1); pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def ll(p, a, c):
        return (a * np.log(1 - p) if p < 1 and a else 0) + (c * np.log(p) if p > 0 and c else 0)

    lr = -2 * (ll(pi, n00 + n10, n01 + n11) - ll(pi0, n00, n01) - ll(pi1, n10, n11))
    return {"n01": n01, "n11": n11, "pi0": pi0, "pi1": pi1, "LR_ind": float(lr),
            "p_value_ind": float(stats.chi2.sf(lr, 1))}


def basel_zone(breaches_last_250: int) -> str:
    if breaches_last_250 <= 4:
        return "Green"
    if breaches_last_250 <= 9:
        return "Yellow"
    return "Red"


def backtest_var(mkt_return: pd.Series, var_series: pd.Series, conf: float) -> dict:
    d = pd.DataFrame({"r": mkt_return, "var": var_series}).dropna()
    breaches = d["r"] < -d["var"]
    k = kupiec_pof(breaches, conf)
    c = christoffersen(breaches)
    lr_cc = (k.get("LR_pof", np.nan) or 0) + (c.get("LR_ind", np.nan) or 0)
    return {**k, **c, "LR_cc": lr_cc, "p_value_cc": float(stats.chi2.sf(lr_cc, 2)),
            "basel_zone_last_250": basel_zone(int(breaches.iloc[-250:].sum())), "breaches_series": breaches}
