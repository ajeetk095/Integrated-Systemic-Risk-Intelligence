"""
Dashboard-level risk metrics and the risk classification.

Sub-indicators are expressed as POINT-IN-TIME percentiles (expanding rank,
min 252 obs) so different units become comparable without choosing weights,
and no future data enters any day's value.

Risk classification (rule-based, directly from the integrated system):
    channels active   0 → Normal, 1 → Elevated, 2 → High (= integrated warning),
                      3 → Critical
This reuses the notebook's corroboration rule instead of inventing a new
weighted score; the escalation playbook is in documentation/MODEL_DOCUMENTATION.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.config import RISK_LEVELS

ESCALATION = {
    "Normal": "Routine monitoring. Review weekly.",
    "Elevated": "One channel active. Increase monitoring to daily; check which channel and whether it is persistent.",
    "High": "Integrated warning (≥2 channels). Escalate to risk committee; review concentration, funding and "
            "liquidity buffers; run stress scenarios.",
    "Critical": "All three channels active. Treat as systemic stress: daily committee, liquidity contingency "
                "plan review, reassess hedges and counterparty exposure.",
}


def pit_percentile(s: pd.Series, min_periods: int = 252) -> pd.Series:
    return s.expanding(min_periods=min_periods).rank(pct=True)


def classify(n_active: pd.Series) -> pd.Series:
    return n_active.clip(0, 3).astype(int).map(dict(enumerate(RISK_LEVELS)))


def sub_indicators(df: pd.DataFrame, asset_cols: list[str], signal_df: pd.DataFrame, sri: pd.DataFrame) -> pd.DataFrame:
    mkt = df[asset_cols].mean(axis=1)
    realized_vol = mkt.rolling(21).std() * np.sqrt(252)
    out = pd.DataFrame(index=df.index)
    out["volatility_ann"] = realized_vol
    out["avg_corr"] = signal_df["avg_corr"]
    out["credit_spread"] = df["credit_spread"]
    out["funding_composite_z"] = signal_df["funding_composite_z"]
    out["SRI"] = sri["SRI"]
    out["volatility_pct"] = pit_percentile(realized_vol)
    out["correlation_pct"] = pit_percentile(signal_df["avg_corr"])
    out["credit_pct"] = pit_percentile(df["credit_spread"])
    out["funding_pct"] = pit_percentile(df["funding_spread"])
    out["SRI_pct"] = pit_percentile(sri["SRI"])
    out["n_channels_active"] = signal_df["n_channels_active"]
    out["risk_level"] = classify(signal_df["n_channels_active"])
    return out


def key_developments(ind: pd.DataFrame, lookback: int = 21) -> list[str]:
    """Plain-language list of the largest percentile moves over the last month (computed, not hardcoded)."""
    names = {"volatility_pct": "Market volatility", "correlation_pct": "Cross-asset correlation",
             "credit_pct": "Credit spread", "funding_pct": "Funding spread", "SRI_pct": "Systemic Risk Indicator"}
    valid = ind.dropna(subset=list(names))
    if len(valid) <= lookback:
        return []
    now, then = valid.iloc[-1], valid.iloc[-1 - lookback]
    moves = sorted(((names[k], now[k] - then[k], now[k]) for k in names), key=lambda x: -abs(x[1]))
    out = []
    for name, d, lvl in moves:
        if abs(d) < 0.05:
            continue
        out.append(f"{name} {'rose' if d > 0 else 'fell'} {abs(d)*100:.0f} percentile points over "
                   f"{lookback} trading days (now at the {lvl*100:.0f}th historical percentile).")
    return out or ["No sub-indicator moved more than 5 percentile points over the last month."]
