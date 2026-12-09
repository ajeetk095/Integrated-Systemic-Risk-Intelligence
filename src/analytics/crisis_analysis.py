"""
Historical crisis validation (assignment Step 2): per-crisis panels with a
user-adjustable observation window, data-coverage checks, first-warning
dates for every channel and the VaR benchmark, and summary statistics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.config import CRISIS_NOTES, STRESS_WINDOWS
from .early_warning import first_flag_dates


def crisis_window(start: str, end: str, pre_days: int = 90, post_days: int = 60) -> tuple[pd.Timestamp, pd.Timestamp]:
    return (pd.Timestamp(start) - pd.tseries.offsets.BDay(pre_days), pd.Timestamp(end) + pd.tseries.offsets.BDay(post_days))


def coverage_check(df: pd.DataFrame, start, end) -> dict:
    sub = df.loc[start:end]
    return {"rows": len(sub), "first": str(sub.index.min().date()) if len(sub) else None,
            "last": str(sub.index.max().date()) if len(sub) else None,
            "covered": len(sub) > 20, "missing_by_col": sub.isna().mean().round(3).to_dict()}


def crisis_summary(df: pd.DataFrame, asset_cols: list[str], signal_df: pd.DataFrame, sri: pd.DataFrame,
                   name: str, lookback: int = 60, window: tuple | None = None) -> dict:
    s, e = window or STRESS_WINDOWS[name]
    s, e = pd.Timestamp(s), pd.Timestamp(e)
    mkt = signal_df["mkt_return"]
    in_win = mkt.loc[s:e]
    pre = mkt.loc[:s].iloc[-lookback - 1:-1]
    cum = (in_win.cumsum()).min() if len(in_win) else np.nan
    firsts = first_flag_dates(signal_df, s, lookback,
                              cols=["integrated_flag", "traditional_VaR_flag", "channel_1_correlation_credit_SRI",
                                    "channel_2_credit_loss_x_correlation", "channel_3_funding_stress_regime"])
    lead = {}
    for k, d in firsts.items():
        lead[k] = None if d is None else int(len(signal_df.loc[d:s]) - 1)
    return {
        "name": name, "start": str(s.date()), "end": str(e.date()), "note": CRISIS_NOTES.get(name, ""),
        "coverage": coverage_check(df, s, e),
        "max_cum_drawdown_in_window": float(cum) if pd.notna(cum) else None,
        "realized_vol_pre_ann": float(pre.std() * np.sqrt(252)) if len(pre) else None,
        "realized_vol_in_ann": float(in_win.std() * np.sqrt(252)) if len(in_win) else None,
        "avg_corr_pre": float(signal_df["avg_corr"].loc[pre.index].mean()) if len(pre) else None,
        "avg_corr_in": float(signal_df["avg_corr"].loc[in_win.index].mean()) if len(in_win) else None,
        "credit_spread_change_pct_pts": float(df["credit_spread"].loc[s:e].iloc[-1] - df["credit_spread"].loc[:s].iloc[-1])
        if len(df.loc[s:e]) else None,
        "funding_spread_peak": float(df["funding_spread"].loc[s:e].max()) if len(df.loc[s:e]) else None,
        "SRI_peak": float(sri["SRI"].loc[s:e].max()) if len(sri.loc[s:e]) else None,
        "first_flag_dates": {k: (str(v.date()) if v is not None else None) for k, v in firsts.items()},
        "lead_days": lead,
        "integrated_flag_share_in_window": float(signal_df["integrated_flag"].loc[s:e].mean()) if len(in_win) else None,
        "var_flag_share_in_window": float(signal_df["traditional_VaR_flag"].loc[s:e].mean()) if len(in_win) else None,
    }


def comparison_table(summaries: list[dict]) -> pd.DataFrame:
    rows = []
    for d in summaries:
        rows.append({"crisis": d["name"], "window": f"{d['start']} → {d['end']}",
                     "integrated lead (days)": d["lead_days"].get("integrated_flag"),
                     "VaR lead (days)": d["lead_days"].get("traditional_VaR_flag"),
                     "max cum. drawdown": d["max_cum_drawdown_in_window"],
                     "vol pre → in (ann.)": f"{(d['realized_vol_pre_ann'] or 0):.1%} → {(d['realized_vol_in_ann'] or 0):.1%}",
                     "avg corr pre → in": f"{(d['avg_corr_pre'] or 0):.2f} → {(d['avg_corr_in'] or 0):.2f}",
                     "Δ credit spread (pp)": d["credit_spread_change_pct_pts"], "SRI peak": d["SRI_peak"]})
    return pd.DataFrame(rows).set_index("crisis")
