"""
Block-bootstrap correlation uncertainty — Step 3(a) validation.

Notebook-exact (cell 27): moving-block bootstrap (block = 5 days, 1000
replications, seed 7) of the average pairwise correlation of a return window.
Extensions: per-pair confidence intervals and a rolling CI band.
Interpretation note (also in the notebook): non-overlapping CIs are
suggestive, not a formal two-sample test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _block_indices(rng, n: int, block: int) -> np.ndarray:
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=n_blocks)
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def block_bootstrap_avg_corr_ci(returns: pd.DataFrame, n_boot: int = 1000, block_size: int = 5,
                                ci: float = 0.95, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    vals = returns.values
    n, k = vals.shape
    if n < block_size + 5 or k < 2:
        raise ValueError("Bootstrap window is too small for the requested block size/assets.")
    iu = np.triu_indices(k, k=1)
    observed = np.nanmean(np.corrcoef(vals, rowvar=False)[iu])
    n_blocks = int(np.ceil(n / block_size))
    boot = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        boot[b] = np.nanmean(np.corrcoef(vals[idx], rowvar=False)[iu])
    a = 1 - ci
    lo, hi = np.nanpercentile(boot, [100 * a / 2, 100 * (1 - a / 2)])
    return {"observed": observed, "ci_low": lo, "ci_high": hi, "boot_std": np.nanstd(boot), "n_obs": n}


def pairwise_bootstrap_ci(returns: pd.DataFrame, n_boot: int = 500, block_size: int = 5, ci: float = 0.95,
                          seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vals, cols = returns.values, list(returns.columns)
    n, k = vals.shape
    iu = np.triu_indices(k, k=1)
    boots = np.empty((n_boot, len(iu[0])))
    for b in range(n_boot):
        boots[b] = np.corrcoef(vals[_block_indices(rng, n, block_size)], rowvar=False)[iu]
    obs = np.corrcoef(vals, rowvar=False)[iu]
    a = 1 - ci
    lo, hi = np.nanpercentile(boots, [100 * a / 2, 100 * (1 - a / 2)], axis=0)
    return pd.DataFrame({"pair": [f"{cols[i]}–{cols[j]}" for i, j in zip(*iu)], "observed": obs,
                         "ci_low": lo, "ci_high": hi, "width": hi - lo,
                         "excludes_zero": (lo > 0) | (hi < 0)}).set_index("pair")


def rolling_bootstrap_band(returns: pd.DataFrame, window: int = 60, step: int = 20, n_boot: int = 200,
                           block_size: int = 5, seed: int = 7) -> pd.DataFrame:
    rows = []
    for i in range(window, len(returns) + 1, step):
        w = returns.iloc[i - window: i]
        r = block_bootstrap_avg_corr_ci(w, n_boot=n_boot, block_size=block_size, seed=seed)
        rows.append({"date": w.index[-1], **r})
    return pd.DataFrame(rows).set_index("date")


def precrisis_table(returns: pd.DataFrame, windows: dict, calm: tuple, n_boot=1000, block=5, seed=7,
                    pre_days: int = 60) -> pd.DataFrame:
    """Notebook-exact Step 3(a) table: 60 business days before each window vs a calm baseline."""
    out = {}
    for name, (s, _) in windows.items():
        s_ts = pd.Timestamp(s)
        w = returns.loc[s_ts - pd.tseries.offsets.BDay(pre_days): s_ts - pd.tseries.offsets.BDay(1)]
        if len(w) >= block + 5:
            out[name] = block_bootstrap_avg_corr_ci(w, n_boot, block, seed=seed)
    cw = returns.loc[calm[0]: calm[1]]
    if len(cw) >= block + 5:
        out[f"Calm baseline ({calm[0][:4]} Q1)"] = block_bootstrap_avg_corr_ci(cw, n_boot, block, seed=seed)
    return pd.DataFrame(out).T
