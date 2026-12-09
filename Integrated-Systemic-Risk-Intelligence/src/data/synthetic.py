"""
Notebook synthetic fallback — REPRODUCTION / TESTING ONLY.

This is a verbatim port of `_synthetic_data()` from CRGWP1.ipynb (cell 6).
Every number in the executed notebook and in the submitted report was
produced from this generator (the notebook's FRED pull returned 0 rows), so
the app ships it for exactly two purposes:

  1. Regression tests proving the app's model code reproduces the notebook.
  2. An explicitly labelled "Notebook reproduction (SIMULATED)" mode.

It is never used as a silent fallback for failed live downloads, and every
output built on it carries the status `Simulated`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.config import EQUITY_TICKERS, NOTEBOOK_END, NOTEBOOK_START, STRESS_WINDOWS


def notebook_synthetic_dataset(seed: int = 42) -> tuple[pd.DataFrame, list[str]]:
    np.random.seed(seed)  # notebook sets the global seed immediately before generation
    dates = pd.bdate_range(NOTEBOOK_START, NOTEBOOK_END)
    n = len(dates)
    n_assets = len(EQUITY_TICKERS)

    common_factor = np.zeros(n)
    idio = np.random.normal(0, 1, size=(n, n_assets))

    omega, alpha, beta = 2.4e-6, 0.08, 0.90
    sigma2 = np.zeros(n)
    sigma2[0] = omega / (1 - alpha - beta)
    eps = np.random.normal(0, 1, n)
    for t in range(1, n):
        sigma2[t] = omega + alpha * (common_factor[t - 1] ** 2) + beta * sigma2[t - 1]
        common_factor[t] = np.sqrt(sigma2[t]) * eps[t]

    loadings = np.random.uniform(0.4, 0.9, n_assets)
    base_corr_load = 0.35

    stress_intensity = pd.Series(0.0, index=dates)
    ramp_up_days, decay_days = 25, 15
    for _, (s, e) in STRESS_WINDOWS.items():
        s_ts, e_ts = pd.Timestamp(s), pd.Timestamp(e)
        build_start = s_ts - pd.tseries.offsets.BDay(ramp_up_days)
        decay_end = e_ts + pd.tseries.offsets.BDay(decay_days)
        build_mask = (dates >= build_start) & (dates < s_ts)
        n_build = build_mask.sum()
        if n_build > 0:
            ramp_vals = np.linspace(0, 1, n_build, endpoint=False)
            stress_intensity.loc[dates[build_mask]] = np.maximum(stress_intensity.loc[dates[build_mask]].values, ramp_vals)
        hold_mask = (dates >= s_ts) & (dates <= e_ts)
        stress_intensity.loc[dates[hold_mask]] = 1.0
        decay_mask = (dates > e_ts) & (dates <= decay_end)
        n_decay = decay_mask.sum()
        if n_decay > 0:
            decay_vals = np.linspace(1, 0, n_decay, endpoint=False)
            stress_intensity.loc[dates[decay_mask]] = np.maximum(stress_intensity.loc[dates[decay_mask]].values, decay_vals)
    stress_intensity = stress_intensity.values

    returns = np.zeros((n, n_assets))
    crisis_loading_boost = 1.0 + 1.8 * stress_intensity
    stress_market_shock = -0.0045 * stress_intensity
    for j in range(n_assets):
        returns[:, j] = (
            stress_market_shock
            + loadings[j] * base_corr_load * crisis_loading_boost * common_factor
            + (1 - base_corr_load * crisis_loading_boost * 0.5) * idio[:, j] * np.sqrt(np.abs(sigma2)) * 0.6
        )
    rets = pd.DataFrame(returns, index=dates, columns=EQUITY_TICKERS)

    ig = np.zeros(n)
    ig[0] = 0.9
    for t in range(1, n):
        target = 0.85 + 6.5 * stress_intensity[t]
        ig[t] = ig[t - 1] + 0.06 * (target - ig[t - 1]) + np.random.normal(0, 0.03)
    ig = np.clip(ig, 0.4, None)

    hy = ig * 3.2 + np.random.normal(0, 0.15, n).cumsum() * 0.01
    hy = np.clip(hy, ig * 1.5, None)

    ted = np.zeros(n)
    ted[0] = 0.3
    funding_stress_boost = stress_intensity.copy()
    funding_stress_boost[(dates >= "2020-02-15") & (dates <= "2020-04-15")] *= 0.55
    for t in range(1, n):
        target = 0.28 + 3.0 * funding_stress_boost[t]
        ted[t] = ted[t - 1] + 0.10 * (target - ted[t - 1]) + np.random.normal(0, 0.02)
    ted = np.clip(ted, 0.05, None)

    xccy = np.zeros(n)
    for t in range(1, n):
        target = -5 - 45 * funding_stress_boost[t]
        xccy[t] = xccy[t - 1] + 0.08 * (target - xccy[t - 1]) + np.random.normal(0, 1.2)

    credit = pd.DataFrame({"ig_oas": ig, "hy_oas": hy, "ted_spread": ted, "xccy_basis_proxy": xccy}, index=dates)
    raw = rets.join(credit, how="inner")

    # Map to the app's model column contract (values unchanged)
    df = raw[EQUITY_TICKERS].copy()
    df["credit_spread"] = raw["ig_oas"]
    df["quality_spread"] = raw["hy_oas"] - raw["ig_oas"]
    df["funding_spread"] = raw["ted_spread"]
    df["xccy_basis_proxy"] = raw["xccy_basis_proxy"]
    df["ig_oas"], df["hy_oas"] = raw["ig_oas"], raw["hy_oas"]
    return df, list(EQUITY_TICKERS)
