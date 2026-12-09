"""
Component A (part 2) — Composite Systemic Risk Indicator (SRI).

    SRI_t = z(AR_t) · (1 + max(z(CreditWideningSpeed_t), 0))

Notebook-exact (cell 9). Normalisation: trailing 252-day z-scores
(min_periods = 84). Weighting: multiplicative, no free weights — the credit
term can only *amplify* the correlation term, which is the integration
hypothesis. Threshold: trailing 252-day 90th percentile of the SRI.

AUDIT F3: the notebook's threshold window includes day t itself; with
`faithful=False` it is lagged one day so the flag uses information through t−1.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .pca_risk import absorption_ratio


def zscore(series: pd.Series, window: int = 252) -> pd.Series:
    roll = series.rolling(window, min_periods=window // 3)
    return (series - roll.mean()) / roll.std().replace(0, np.nan)


def credit_widening_speed(credit_spread: pd.Series, window: int = 10) -> pd.Series:
    return credit_spread.diff().rolling(window).mean()


def systemic_risk_indicator(
    returns: pd.DataFrame, credit_spread: pd.Series, ar_window: int = 60, n_components_frac: float = 0.2,
    z_window: int = 252, threshold_q: float = 0.90, threshold_window: int = 252, speed_window: int = 10,
    faithful: bool = True, ar: pd.Series | None = None,
) -> pd.DataFrame:
    ar = absorption_ratio(returns, ar_window, n_components_frac) if ar is None else ar
    ar_z = zscore(ar, z_window)
    cw = credit_widening_speed(credit_spread, speed_window)
    cw_z = zscore(cw, z_window)
    cw_pos = cw_z.clip(lower=0)
    sri = ar_z * (1 + cw_pos)
    thr = sri.rolling(threshold_window, min_periods=100).quantile(threshold_q)
    if not faithful:
        thr = thr.shift(1)
    flag = sri > thr
    return pd.DataFrame({
        "AR": ar, "AR_z": ar_z, "credit_widening_speed": cw, "credit_widening_z": cw_z,
        "SRI": sri, "SRI_threshold": thr, "SRI_flag": flag,
        # Exact additive attribution of the product form: SRI = AR_z + AR_z·cw⁺
        "contrib_correlation": ar_z, "contrib_credit_amplification": ar_z * cw_pos,
    })


def sri_percentile(sri: pd.Series) -> pd.Series:
    """Expanding (point-in-time) percentile rank of the SRI — no look-ahead."""
    return sri.expanding(min_periods=252).rank(pct=True)


def sensitivity_grid(returns: pd.DataFrame, credit_spread: pd.Series, ar_windows=(40, 60, 90),
                     comp_fracs=(0.1, 0.2, 0.3), threshold_qs=(0.85, 0.90, 0.95), faithful: bool = False) -> pd.DataFrame:
    """Flag rate and SRI–baseline correlation across parameter choices (robustness, not optimisation)."""
    base = systemic_risk_indicator(returns, credit_spread, faithful=faithful)["SRI"]
    rows = []
    cache: dict = {}
    for w, f, q in itertools.product(ar_windows, comp_fracs, threshold_qs):
        key = (w, f)
        if key not in cache:
            cache[key] = absorption_ratio(returns, w, f)
        out = systemic_risk_indicator(returns, credit_spread, ar_window=w, n_components_frac=f,
                                      threshold_q=q, faithful=faithful, ar=cache[key])
        valid = out["SRI"].dropna()
        rows.append({"ar_window": w, "n_components_frac": f, "threshold_q": q,
                     "flag_rate": float(out["SRI_flag"].mean()),
                     "corr_with_baseline_SRI": float(valid.corr(base.reindex(valid.index)))})
    return pd.DataFrame(rows)
