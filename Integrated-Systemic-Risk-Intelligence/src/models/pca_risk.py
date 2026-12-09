"""
Component A (part 1) — PCA eigenvalue monitoring / Absorption Ratio.

Kritzman, Li, Page & Rigobon (2011): AR_t = Σ_{i≤k} λ_i / Σ_i λ_i, eigenvalues
of the trailing-window return covariance, k = ceil(0.2·N). Implementation is
identical to CRGWP1.ipynb cell 9 (window ends at t−1, so AR_t uses only data
available before t). `eigen_spectrum` adds the full eigenvalue path, explained
variance and PC1 stability that the notebook did not expose.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def n_components(n_assets: int, frac: float = 0.2) -> int:
    return max(1, int(np.ceil(frac * n_assets)))


def absorption_ratio(returns: pd.DataFrame, window: int = 60, n_components_frac: float = 0.2) -> pd.Series:
    """Notebook-exact rolling Absorption Ratio."""
    n_assets = returns.shape[1]
    k = n_components(n_assets, n_components_frac)
    ar = pd.Series(index=returns.index, dtype=float, name="AR")
    vals = returns.values
    out = np.full(len(returns), np.nan)
    for i in range(window, len(returns)):
        cov = np.cov(vals[i - window: i], rowvar=False)
        eig = np.clip(np.linalg.eigvalsh(cov)[::-1], 0, None)
        tot = eig.sum()
        out[i] = eig[:k].sum() / tot if tot > 0 else np.nan
    ar[:] = out
    return ar


def eigen_spectrum(returns: pd.DataFrame, window: int = 60, step: int = 1) -> dict[str, pd.DataFrame]:
    """
    Rolling eigen-decomposition: eigenvalues (descending), explained-variance
    shares, PC1 loadings and PC1 direction stability (|cos| between PC1 at t
    and t−step; sign-invariant). Uses the same t−window..t−1 convention as AR.
    """
    vals, idx, cols = returns.values, returns.index, returns.columns
    n = vals.shape[1]
    eig_rows, load_rows, stab, dates = [], [], [], []
    prev = None
    for i in range(window, len(returns), step):
        cov = np.cov(vals[i - window: i], rowvar=False)
        w, v = np.linalg.eigh(cov)
        order = np.argsort(w)[::-1]
        w, v = np.clip(w[order], 0, None), v[:, order]
        pc1 = v[:, 0] * np.sign(v[:, 0].sum() or 1.0)
        eig_rows.append(w)
        load_rows.append(pc1)
        stab.append(float(abs(pc1 @ prev)) if prev is not None else np.nan)
        prev = pc1
        dates.append(idx[i])
    eig = pd.DataFrame(eig_rows, index=dates, columns=[f"λ{j+1}" for j in range(n)])
    share = eig.div(eig.sum(axis=1), axis=0)
    share.columns = [f"PC{j+1}" for j in range(n)]
    return {
        "eigenvalues": eig,
        "explained_variance": share,
        "pc1_loadings": pd.DataFrame(load_rows, index=dates, columns=cols),
        "pc1_stability": pd.Series(stab, index=dates, name="PC1 |cos| vs previous"),
    }


def static_pca(returns: pd.DataFrame) -> dict:
    """Full-window PCA summary for a selected period (eigenvalues, shares, loadings, correlation)."""
    cov = np.cov(returns.values, rowvar=False)
    w, v = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    w, v = np.clip(w[order], 0, None), v[:, order]
    n = len(w)
    return {
        "eigenvalues": pd.Series(w, index=[f"PC{j+1}" for j in range(n)]),
        "explained": pd.Series(w / w.sum(), index=[f"PC{j+1}" for j in range(n)]),
        "loadings": pd.DataFrame(v, index=returns.columns, columns=[f"PC{j+1}" for j in range(n)]),
        "corr": returns.corr(),
    }
