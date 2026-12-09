"""
Integrated early-warning system and its evaluation (assignment Step 2).

Three channels (notebook cell 23):
  1. Correlation × credit SRI flag (Component A).
  2. Credit deterioration × correlation convergence (Component B proxy):
       z(credit loss) > 1  AND  z(avg corr) > 0.5
  3. Funding-stress regime (Component C).
Integrated warning = at least 2 of 3 channels active (corroboration rule).
Benchmark: rolling 250-day historical 99% VaR breach on the equal-weight market.

AUDIT F1 (look-ahead): the notebook feeds channel 2 with the FORWARD 10-day
credit-loss proxy, i.e. information from t+1..t+10. With faithful=False we use
the trailing 10-day change (known at t). F2/F3 lag the VaR and SRI thresholds.

Evaluation (notebook + extensions):
  * lead time: trading days from first flag in the 60-day pre-window to the
    stress-window start (notebook definition);
  * false-positive rate: share of flag days whose forward 20-day cumulative
    market return is above the drawdown threshold (notebook definition);
  * extensions: hit/miss per crisis (TPR), episode-level warnings, flag rate,
    mean warning-episode length and switching frequency (signal stability),
    persistence of flags within the pre-window (detection consistency).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.credit_data import build_credit_loss_proxy, trailing_credit_deterioration
from ..models.dcc_garch import funding_stress_regime
from ..models.quantile_regression import avg_pairwise_correlation
from ..models.systemic_risk import systemic_risk_indicator
from ..models.var_models import traditional_var_signal
from ..utils.config import DEFAULT_PARAMS, STRESS_WINDOWS, ModelParams


def _z(s: pd.Series, w: int = 252, mp: int = 100) -> pd.Series:
    r = s.rolling(w, min_periods=mp)
    return (s - r.mean()) / r.std()


def integrated_early_warning_system(df: pd.DataFrame, asset_cols: list[str], p: ModelParams = DEFAULT_PARAMS,
                                    precomputed: dict | None = None) -> pd.DataFrame:
    pre = precomputed or {}
    mkt_return = df[asset_cols].mean(axis=1)
    sri_out = pre.get("sri") if pre.get("sri") is not None else systemic_risk_indicator(
        df[asset_cols], df["credit_spread"], ar_window=p.ar_window, n_components_frac=p.n_components_frac,
        z_window=p.z_window, threshold_q=p.sri_threshold_q, threshold_window=p.sri_threshold_window,
        speed_window=p.credit_speed_window, faithful=p.faithful)
    ch1 = sri_out["SRI_flag"].fillna(False).astype(bool)

    avg_corr = pre.get("avg_corr") if pre.get("avg_corr") is not None else avg_pairwise_correlation(df[asset_cols], p.corr_window)
    if p.faithful:
        credit_signal = build_credit_loss_proxy(df["quality_spread"], p.credit_loss_horizon)
    else:
        credit_signal = trailing_credit_deterioration(df["quality_spread"], p.credit_loss_horizon)
    credit_z, corr_z = _z(credit_signal), _z(avg_corr)
    ch2 = ((credit_z > p.channel2_credit_z) & (corr_z > p.channel2_corr_z)).fillna(False).astype(bool)

    regime, funding_z = funding_stress_regime(df["funding_spread"], df["xccy_basis_proxy"], threshold=p.funding_z_threshold)
    ch3 = (regime == 1).reindex(df.index).fillna(False).astype(bool)

    n_active = ch1.astype(int) + ch2.astype(int) + ch3.astype(int)
    return pd.DataFrame({
        "mkt_return": mkt_return,
        "channel_1_correlation_credit_SRI": ch1,
        "channel_2_credit_loss_x_correlation": ch2,
        "channel_3_funding_stress_regime": ch3,
        "n_channels_active": n_active,
        "integrated_flag": n_active >= p.min_channels,
        "traditional_VaR_flag": traditional_var_signal(mkt_return, p.var_window, p.var_conf, faithful=p.faithful),
        "credit_signal_z": credit_z, "avg_corr_z": corr_z, "funding_composite_z": funding_z,
        "avg_corr": avg_corr,
    })


def forward_cum_return(mkt: pd.Series, lookahead: int = 20) -> pd.Series:
    vals = mkt.values
    out = np.full(len(mkt), np.nan)
    for i in range(len(mkt) - lookahead):
        out[i] = np.sum(vals[i + 1: i + 1 + lookahead])
    return pd.Series(out, index=mkt.index)


def _pre_window(signal_df: pd.DataFrame, start, lookback: int):
    idx = signal_df.index
    window_dates = idx[(idx >= pd.Timestamp(start))]
    if len(window_dates) == 0:
        return None, None
    confirm = window_dates[0]
    look = idx[idx < confirm][-lookback:]
    pre = signal_df.loc[look[0]:confirm] if len(look) else signal_df.loc[:confirm]
    return confirm, pre


def lead_time_and_false_positive_analysis(signal_df: pd.DataFrame, windows: dict = STRESS_WINDOWS,
                                          drawdown_threshold: float = -0.05, lookahead: int = 20,
                                          lookback: int = 60, cols=("integrated_flag", "traditional_VaR_flag")):
    """Notebook-exact lead time and false-positive rate (cell 23, called with −5% in cell 32)."""
    fwd = forward_cum_return(signal_df["mkt_return"], lookahead)
    rows = []
    for name, (start, end) in windows.items():
        in_win = signal_df.index[(signal_df.index >= start) & (signal_df.index <= end)]
        if len(in_win) == 0:
            continue
        confirm, pre = _pre_window(signal_df, start, lookback)
        row = {"stress_period": name}
        for c in cols:
            flagged = pre[pre[c]]
            if flagged.empty:
                row[c.replace("_flag", "") + "_lead_days"] = np.nan
            else:
                row[c.replace("_flag", "") + "_lead_days"] = len(signal_df.loc[flagged.index[0]:confirm]) - 1
        rows.append(row)
    lead = pd.DataFrame(rows).set_index("stress_period") if rows else pd.DataFrame()
    fpr = {}
    for c in cols:
        flagged = signal_df[signal_df[c]]
        fpr[c] = np.nan if flagged.empty else float((fwd.reindex(flagged.index) > drawdown_threshold).sum() / len(flagged))
    return lead, pd.Series(fpr, name="false_positive_rate")


def _episodes(flag: pd.Series) -> pd.DataFrame:
    f = flag.astype(int)
    starts = f.index[(f.diff().fillna(f.iloc[0]) == 1)]
    ends = f.index[(f.diff(-1).fillna(f.iloc[-1]) == 1)]
    return pd.DataFrame({"start": starts[: len(ends)], "end": ends[: len(starts)]})


def extended_evaluation(signal_df: pd.DataFrame, windows: dict = STRESS_WINDOWS, lookback: int = 60,
                        drawdown_threshold: float = -0.05, lookahead: int = 20,
                        cols=("integrated_flag", "traditional_VaR_flag",
                              "channel_1_correlation_credit_SRI", "channel_2_credit_loss_x_correlation",
                              "channel_3_funding_stress_regime")) -> pd.DataFrame:
    """
    Event-based metrics on a common evaluation design for every signal:
      event label   = stress-window start date (STRESS_WINDOWS)
      prediction win = `lookback` trading days before the start
      hit           = ≥1 flag in the prediction window (TPR = hits / covered crises)
      false episode = warning episode starting outside every prediction/stress window
    """
    fwd = forward_cum_return(signal_df["mkt_return"], lookahead)
    alarm_zone = pd.Series(False, index=signal_df.index)
    covered = 0
    for _, (s, e) in windows.items():
        confirm, pre = _pre_window(signal_df, s, lookback)
        if confirm is None or pre is None or len(pre) < lookback // 2:
            continue
        covered += 1
        alarm_zone.loc[pre.index[0]: pd.Timestamp(e)] = True
    rows = []
    for c in cols:
        flag = signal_df[c].astype(bool)
        hits, leads, consistency = 0, [], []
        for _, (s, _e) in windows.items():
            confirm, pre = _pre_window(signal_df, s, lookback)
            if confirm is None or pre is None or len(pre) < lookback // 2:
                continue
            fl = pre[c].astype(bool)
            if fl.any():
                hits += 1
                leads.append(len(signal_df.loc[fl[fl].index[0]:confirm]) - 1)
            consistency.append(float(fl.mean()))
        ep = _episodes(flag) if flag.any() else pd.DataFrame(columns=["start", "end"])
        false_eps = int((~alarm_zone.reindex(ep["start"]).values).sum()) if len(ep) else 0
        lengths = [len(signal_df.loc[a:b]) for a, b in zip(ep["start"], ep["end"])] if len(ep) else []
        flagged = signal_df[flag]
        rows.append({
            "signal": c, "crises_evaluated": covered, "hits": hits, "missed": covered - hits,
            "true_positive_rate": hits / covered if covered else np.nan,
            "mean_lead_days": float(np.mean(leads)) if leads else np.nan,
            "flag_rate": float(flag.mean()),
            "fpr_notebook_def": float((fwd.reindex(flagged.index) > drawdown_threshold).mean()) if len(flagged) else np.nan,
            "warning_episodes": len(ep), "false_episodes": false_eps,
            "share_false_episodes": false_eps / len(ep) if len(ep) else np.nan,
            "mean_episode_length_days": float(np.mean(lengths)) if lengths else np.nan,
            "switches_per_year": float(flag.astype(int).diff().abs().sum() / (len(flag) / 252)),
            "pre_window_flag_share": float(np.mean(consistency)) if consistency else np.nan,
        })
    return pd.DataFrame(rows).set_index("signal")


def first_flag_dates(signal_df: pd.DataFrame, start, lookback: int = 60, cols=None) -> dict:
    cols = cols or [c for c in signal_df.columns if c.endswith("_flag") or c.startswith("channel_")]
    confirm, pre = _pre_window(signal_df, start, lookback)
    if pre is None:
        return {}
    out = {}
    for c in cols:
        fl = pre[c].astype(bool)
        out[c] = fl[fl].index[0] if fl.any() else None
    return out
