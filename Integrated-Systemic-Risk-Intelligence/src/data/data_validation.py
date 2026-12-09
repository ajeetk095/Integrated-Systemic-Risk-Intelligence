"""Data-quality checks producing a per-column report shown in the app."""
from __future__ import annotations

import numpy as np
import pandas as pd


def infer_frequency(idx: pd.DatetimeIndex) -> str:
    if len(idx) < 3:
        return "unknown"
    gaps = pd.Series(idx).diff().dt.days.dropna()
    med = gaps.median()
    if med <= 1.5:
        return "daily"
    if med <= 8:
        return "weekly"
    if med <= 35:
        return "monthly"
    return "irregular"


def quality_report(df: pd.DataFrame, z_outlier: float = 6.0) -> pd.DataFrame:
    """Missing share, duplicates, outliers (|robust z| > z_outlier), staleness, frequency."""
    rows = []
    dup_dates = int(df.index.duplicated().sum())
    for col in df.columns:
        s = df[col]
        valid = s.dropna()
        if valid.empty:
            rows.append({"series": col, "n_obs": 0, "missing_pct": 100.0, "status": "EMPTY"})
            continue
        med = valid.median()
        mad = (valid - med).abs().median() * 1.4826
        robust_z = (valid - med).abs() / (mad if mad > 0 else np.nan)
        n_out = int((robust_z > z_outlier).sum()) if mad > 0 else 0
        max_run = int(valid.diff().eq(0).astype(int).groupby(valid.diff().ne(0).cumsum()).sum().max() or 0)
        missing_pct = float(s.isna().mean() * 100)
        status = "OK"
        if missing_pct > 20:
            status = "WARN: >20% missing"
        if max_run > 20:
            status = "WARN: stale run >20 obs"
        rows.append({
            "series": col, "n_obs": int(valid.size), "first_obs": str(valid.index.min().date()),
            "last_obs": str(valid.index.max().date()), "missing_pct": round(missing_pct, 2),
            "duplicate_dates": dup_dates, "robust_outliers": n_out, "longest_flat_run": max_run,
            "frequency": infer_frequency(valid.index), "mean": float(valid.mean()), "std": float(valid.std()),
            "min": float(valid.min()), "max": float(valid.max()), "status": status,
        })
    return pd.DataFrame(rows).set_index("series")


def validate_return_matrix(returns: pd.DataFrame) -> list[str]:
    """Checks required before PCA / DCC: finite, non-constant, enough rows, plausible magnitudes."""
    issues = []
    if returns.shape[0] < 300:
        issues.append(f"Only {returns.shape[0]} return observations; at least 300 recommended.")
    if not np.isfinite(returns.to_numpy()).all():
        issues.append("Return matrix contains NaN/inf values.")
    zero_var = [c for c in returns.columns if returns[c].std() == 0]
    if zero_var:
        issues.append(f"Zero-variance columns: {zero_var}")
    extreme = (returns.abs() > 0.5).sum()
    extreme = extreme[extreme > 0]
    if not extreme.empty:
        issues.append(f"Daily |log return| > 50% detected: {extreme.to_dict()} — check for bad ticks.")
    if returns.index.duplicated().any():
        issues.append("Duplicate dates in return matrix.")
    return issues
