"""
Risk-cascade analysis (assignment Step 1 'model interactions').

Hypothesised chain:  volatility → correlation → funding → credit → systemic risk.
We TEST rather than assume it, with three tools whose outputs are labelled
"predictive precedence", never "causality":

  1. Lead-lag cross-correlations of daily changes (k = −20..+20).
  2. Pairwise Granger tests (statsmodels, lags 1..L, min p-value reported,
     on first differences to avoid spurious levels regressions). Feedback is
     checked by testing BOTH directions.
  3. Event sequencing: within a crisis window, the first date each indicator
     crosses its trailing z-score threshold.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

def _granger(arr, max_lag):
    """statsmodels removed the `verbose` kwarg in 0.15; support both signatures silently."""
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        try:
            return grangercausalitytests(arr, maxlag=max_lag, verbose=False)
        except TypeError:
            return grangercausalitytests(arr, maxlag=max_lag)


CASCADE_ORDER =["Volatility", "Correlation", "Funding", "Credit", "Systemic risk"]


def cascade_panel(df: pd.DataFrame, asset_cols: list[str], signal_df: pd.DataFrame, sri: pd.DataFrame) -> pd.DataFrame:
    mkt = df[asset_cols].mean(axis=1)
    return pd.DataFrame({
        "Volatility": mkt.rolling(21).std() * np.sqrt(252),
        "Correlation": signal_df["avg_corr"],
        "Funding": df["funding_spread"],
        "Credit": df["credit_spread"],
        "Systemic risk": sri["SRI"],
    }).dropna()


def zscores(panel: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    r = panel.rolling(window, min_periods=window // 3)
    return (panel - r.mean()) / r.std()


def lead_lag_matrix(panel: pd.DataFrame, max_lag: int = 20) -> pd.DataFrame:
    """For each ordered pair (X, Y): lag k* maximising |corr(ΔX_{t−k}, ΔY_t)| and its value. k*>0 ⇒ X leads."""
    d = panel.diff().dropna()
    rows = []
    for x in d.columns:
        for y in d.columns:
            if x == y:
                continue
            best = (0, 0.0)
            for k in range(-max_lag, max_lag + 1):
                c = d[x].shift(k).corr(d[y])
                if pd.notna(c) and abs(c) > abs(best[1]):
                    best = (k, c)
            rows.append({"from": x, "to": y, "best_lag_days": best[0], "corr_at_best_lag": best[1],
                         "contemporaneous_corr": d[x].corr(d[y])})
    return pd.DataFrame(rows)


def granger_matrix(panel: pd.DataFrame, max_lag: int = 5, alpha: float = 0.05) -> pd.DataFrame:
    d = panel.diff().dropna()
    rows = []
    for x in d.columns:
        for y in d.columns:
            if x == y:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    res = _granger(d[[y, x]].values, max_lag)
                    ps = {lag: r[0]["ssr_ftest"][1] for lag, r in res.items()}
                    fs = {lag: r[0]["ssr_ftest"][0] for lag, r in res.items()}
                    best = min(ps, key=ps.get)
                    rows.append({"from": x, "to": y, "best_lag": best, "F_stat": fs[best], "p_value": ps[best],
                                 # Bonferroni across the lags searched
                                 "significant": ps[best] * max_lag < alpha})
                except Exception as exc:  # noqa: BLE001
                    rows.append({"from": x, "to": y, "best_lag": None, "F_stat": np.nan, "p_value": np.nan,
                                 "significant": False, "error": str(exc)})
    out = pd.DataFrame(rows)
    if not out.empty:
        sig = out.set_index(["from", "to"])["significant"]
        out["feedback_loop"] = [bool(sig.get((r["from"], r["to"]), False) and sig.get((r["to"], r["from"]), False))
                                for _, r in out.iterrows()]
    return out


def event_sequence(panel: pd.DataFrame, start, end, pre_days: int = 90, z_threshold: float = 1.5) -> pd.DataFrame:
    z = zscores(panel)
    s = pd.Timestamp(start) - pd.tseries.offsets.BDay(pre_days)
    sub = z.loc[s:pd.Timestamp(end)]
    rows = []
    for c in sub.columns:
        hit = sub.index[sub[c] > z_threshold]
        rows.append({"indicator": c, "first_cross": hit[0] if len(hit) else pd.NaT,
                     "peak_z": float(sub[c].max()) if len(sub) else np.nan,
                     "peak_date": sub[c].idxmax() if sub[c].notna().any() else pd.NaT})
    out = pd.DataFrame(rows).sort_values("first_cross", na_position="last").reset_index(drop=True)
    out["order"] = np.where(out["first_cross"].notna(), np.arange(1, len(out) + 1), np.nan)
    return out


def hypothesis_check(seq: pd.DataFrame) -> str:
    observed = [r for r in seq.dropna(subset=["first_cross"])["indicator"]]
    hyp = [c for c in CASCADE_ORDER if c in observed]
    if len(observed) < 2:
        return "Too few threshold crossings to assess ordering in this window."
    if observed == hyp:
        return "Observed crossing order matches the hypothesised cascade order (for indicators that crossed)."
    return f"Observed order {' → '.join(observed)} differs from hypothesised {' → '.join(hyp)}."
