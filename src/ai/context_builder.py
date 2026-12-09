"""
Builds the validated, structured context the AI receives (schema from the
project brief, section 11). Every number is copied from computed results;
missing values stay null rather than being guessed.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd


def _num(x, nd=4):
    try:
        if x is None:
            return None
        x = float(x)
        return None if math.isnan(x) or math.isinf(x) else round(x, nd)
    except (TypeError, ValueError):
        return None


def build_snapshot(bundle: dict) -> dict:
    ds = bundle["dataset"]
    ind = bundle["indicators"].dropna(subset=["SRI"])
    sig = bundle["signals"]
    if ind.empty:
        return {"observation_date": None, "risk_classification": "Not available", "data_status": ds.status.value}
    last = ind.iloc[-1]
    d = ind.index[-1]
    s_last = sig.loc[d]
    sri_row = bundle["sri"].loc[d]
    factors = []
    names = {"channel_1_correlation_credit_SRI": "Correlation × credit SRI above threshold",
             "channel_2_credit_loss_x_correlation": "Credit deterioration with correlation convergence",
             "channel_3_funding_stress_regime": "Funding-stress regime"}
    for k, v in names.items():
        if bool(s_last[k]):
            factors.append(v)
    warnings = []
    if ds.is_simulated:
        warnings.append("SIMULATED dataset: notebook reproduction, not empirical evidence.")
    if bundle["params"].faithful:
        warnings.append("Notebook-faithful mode: channel 2 uses a forward-looking credit proxy (look-ahead bias).")
    warnings += [f"Data issue: {e}" for e in ds.return_issues]
    warnings += [f"Provider failure: {k}" for k in ds.errors]
    return {
        "observation_date": str(d.date()),
        "systemic_risk_indicator": _num(last["SRI"]),
        "systemic_risk_threshold": _num(sri_row["SRI_threshold"]),
        "systemic_risk_percentile": _num(last["SRI_pct"]),
        "absorption_ratio": _num(sri_row["AR"]),
        "sri_contribution_correlation": _num(sri_row["contrib_correlation"]),
        "sri_contribution_credit_amplification": _num(sri_row["contrib_credit_amplification"]),
        "credit_stress_indicator": {"credit_spread_pct": _num(last["credit_spread"]), "percentile": _num(last["credit_pct"])},
        "funding_stress_indicator": {"funding_composite_z": _num(last["funding_composite_z"]), "funding_percentile": _num(last["funding_pct"])},
        "volatility_indicator": {"realized_vol_21d_ann": _num(last["volatility_ann"]), "percentile": _num(last["volatility_pct"])},
        "correlation_indicator": {"avg_pairwise_corr_60d": _num(last["avg_corr"]), "percentile": _num(last["correlation_pct"])},
        "channels_active": int(last["n_channels_active"]),
        "risk_classification": str(last["risk_level"]),
        "data_status": ds.status.value,
        "data_source": ds.source_label,
        "contributing_factors": factors,
        "model_warnings": warnings,
    }


def build_context(bundle: dict, extra: dict | None = None) -> dict:
    ctx = {"current_snapshot": build_snapshot(bundle)}
    ds = bundle["dataset"]
    ctx["analysis_period"] = {"start": str(ds.df.index.min().date()), "end": str(ds.df.index.max().date()),
                              "assets": ds.asset_cols, "mode": "faithful-notebook" if bundle["params"].faithful else "corrected"}
    lt = bundle.get("lead_table")
    if lt is not None and len(lt):
        ctx["crisis_lead_times_trading_days"] = {k: {c: _num(v) for c, v in row.items()} for k, row in lt.iterrows()}
    if bundle.get("fpr") is not None:
        ctx["false_positive_rates"] = {k: _num(v) for k, v in bundle["fpr"].items()}
    ev = bundle.get("evaluation")
    if ev is not None:
        ctx["early_warning_evaluation"] = {k: {c: _num(v) if not isinstance(v, str) else v for c, v in row.items()}
                                           for k, row in ev.iterrows()}
    if bundle.get("regime_comparison") is not None:
        ctx["funding_regime_comparison"] = {k: {c: _num(v) for c, v in row.items()} for k, row in bundle["regime_comparison"].iterrows()}
    if bundle.get("regime_test"):
        ctx["funding_regime_corr_difference_test"] = {k: _num(v) for k, v in bundle["regime_test"].items()}
    if bundle.get("bootstrap_table") is not None:
        ctx["bootstrap_precrisis_correlation"] = {k: {c: _num(v) for c, v in row.items()} for k, row in bundle["bootstrap_table"].iterrows()}
    if bundle.get("qr_incremental"):
        ctx["quantile_regression_oos_tau_0.95"] = {k: _num(v) if not isinstance(v, str) else v for k, v in bundle["qr_incremental"].items()}
    if bundle.get("improvements"):
        ctx["eight_improvements"] = [{"n": i["n"], "title": i["title"], "verdict": i["verdict"], "evidence": i["evidence"]}
                                     for i in bundle["improvements"]]
    if extra:
        ctx.update(extra)
    return ctx


def to_json(ctx: dict, max_chars: int = 14000) -> str:
    s = json.dumps(ctx, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    return s if len(s) <= max_chars else s[:max_chars] + "\n... (truncated)"


def crisis_context(summaries: list[dict]) -> dict:
    return {"crisis_summaries": [{k: v for k, v in s.items() if k != "coverage"} for s in summaries]}


def risk_history(bundle: dict) -> pd.DataFrame:
    return bundle["indicators"][["SRI", "risk_level", "n_channels_active"]].dropna()
