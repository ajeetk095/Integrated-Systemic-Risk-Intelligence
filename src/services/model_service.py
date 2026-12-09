"""
Orchestration: one place where user selections flow into data → models →
analytics. Pages call only these functions, so a changed date range or asset
group always triggers real recomputation.

Caching: functions take only hashable primitives and are wrapped with
`st.cache_data` when Streamlit is running (functools.lru_cache otherwise, e.g.
in tests). Expensive extensions (DCC QMLE, bootstrap bands, sensitivity grid)
are separate functions computed on demand.
"""
from __future__ import annotations

import functools
from dataclasses import replace

import pandas as pd

from ..analytics.cascade_analysis import cascade_panel, granger_matrix, lead_lag_matrix
from ..analytics.early_warning import extended_evaluation, integrated_early_warning_system, lead_time_and_false_positive_analysis
from ..analytics.performance_evaluation import evaluate_improvements
from ..analytics.risk_metrics import sub_indicators
from ..data.credit_data import build_credit_loss_proxy
from ..data.preprocessing import ModelDataset, build_real_dataset, build_simulated_dataset
from ..models import bootstrap_correlation as bc
from ..models import dcc_garch as dg
from ..models import har_rv as hr
from ..models import quantile_regression as qr
from ..models import var_models as vm
from ..models.pca_risk import eigen_spectrum
from ..models.systemic_risk import sensitivity_grid, systemic_risk_indicator
from ..utils.config import DEFAULT_PARAMS, PARAM_SPECS, STRESS_WINDOWS, ModelParams
from ..utils.logging_config import get_logger
from ..utils.validation import validate_tickers

log = get_logger(__name__)

MODE_REAL = "Live data (Yahoo Finance + FRED)"
MODE_SIM = "Notebook reproduction (SIMULATED data)"


def _cache(ttl=None, max_entries=16):
    def deco(fn):
        try:
            import streamlit as st
            from streamlit.runtime import exists

            if exists():
                return st.cache_data(ttl=ttl, max_entries=max_entries, show_spinner=False)(fn)
        except Exception:
            pass
        return functools.lru_cache(maxsize=max_entries)(fn)
    return deco


def clear_memory_caches() -> None:
    """Clear the lru_cache fallback used outside Streamlit (st.cache_data is cleared by the caller)."""
    for fn in list(globals().values()):
        if hasattr(fn, "cache_clear"):
            try:
                fn.cache_clear()
            except Exception:  # noqa: BLE001
                pass


def params_for(variant) -> ModelParams:
    """`variant` is either a bool (faithful flag) or (faithful, ((name, value), ...)) with user overrides.
    The tuple form is hashable, so every parameter combination gets its own cache entry."""
    if isinstance(variant, tuple):
        faithful, overrides = variant
        clean = {}
        for k, v in overrides:
            if k not in PARAM_SPECS:
                raise ValueError(f"Unknown parameter override: {k}")
            _, lo, hi, _, _ = PARAM_SPECS[k]
            if not lo <= v <= hi:
                raise ValueError(f"{k}={v} is outside the allowed range [{lo}, {hi}]")
            clean[k] = type(getattr(DEFAULT_PARAMS, k))(v)
        return replace(DEFAULT_PARAMS, faithful=bool(faithful), **clean)
    return replace(DEFAULT_PARAMS, faithful=bool(variant))


def faithful_of(variant) -> bool:
    return bool(variant[0] if isinstance(variant, tuple) else variant)


@_cache(ttl=6 * 3600, max_entries=8)
def load_dataset(mode: str, tickers: tuple, start: str, end: str, funding: str = "cp_bill") -> ModelDataset:
    if mode == MODE_SIM:
        ds = build_simulated_dataset(list(tickers))
        ds.df = ds.df.loc[start:end]
        return ds
    return build_real_dataset(list(tickers), start, end, funding)


@_cache(max_entries=8)
def core_results(mode: str, tickers: tuple, start: str, end: str, funding: str, faithful: bool) -> dict:
    """SRI, average correlation, integrated signals, evaluation — the backbone of every page (~2–4 s)."""
    validate_tickers(list(tickers))
    ds = load_dataset(mode, tickers, start, end, funding)
    p = params_for(faithful)
    df, A = ds.df, list(tickers)
    sri = systemic_risk_indicator(df[A], df["credit_spread"], ar_window=p.ar_window, n_components_frac=p.n_components_frac,
                                  z_window=p.z_window, threshold_q=p.sri_threshold_q,
                                  threshold_window=p.sri_threshold_window, speed_window=p.credit_speed_window,
                                  faithful=p.faithful)
    avg_corr = qr.avg_pairwise_correlation(df[A], p.corr_window)
    sig = integrated_early_warning_system(df, A, p, precomputed={"sri": sri, "avg_corr": avg_corr})
    windows = {k: v for k, v in STRESS_WINDOWS.items() if pd.Timestamp(v[0]) > df.index.min() + pd.Timedelta(days=200)
               and pd.Timestamp(v[0]) < df.index.max()}
    lead, fpr = lead_time_and_false_positive_analysis(sig, windows, p.drawdown_threshold, p.drawdown_lookahead, p.lead_lookback)
    ev = extended_evaluation(sig, windows, p.lead_lookback, p.drawdown_threshold, p.drawdown_lookahead)
    ind = sub_indicators(df, A, sig, sri)
    return {"dataset": ds, "params": p, "sri": sri, "avg_corr": avg_corr, "signals": sig, "lead_table": lead,
            "fpr": fpr, "evaluation": ev, "indicators": ind, "windows": windows,
            "skipped_windows": sorted(set(STRESS_WINDOWS) - set(windows))}


@_cache(max_entries=8)
def quantile_results(mode, tickers, start, end, funding, faithful) -> dict:
    c = core_results(mode, tickers, start, end, funding, faithful)
    df, A, p = c["dataset"].df, list(tickers), c["params"]
    mkt = df[A].mean(axis=1)
    cl = build_credit_loss_proxy(df["quality_spread"], p.credit_loss_horizon)
    res, table, data = qr.fit_quantile_models(mkt, c["avg_corr"], cl, p.quantiles)
    inc = pd.DataFrame([qr.incremental_value_test(data, t, p.qr_train_frac) for t in p.quantiles]).set_index("quantile")
    regime = c["signals"]["channel_3_funding_stress_regime"].astype(int)
    cov = qr.coverage_diagnostics(res, data, regime)
    split = qr.regime_split_fit(data, regime, 0.95)
    preds = pd.DataFrame({f"q{int(t*100)}": r.predict(data) for t, r in res.items()}, index=data.index)
    preds["actual"] = data["credit_loss"]
    resid95 = data["credit_loss"] - res[0.95].predict(data)
    return {"table": table, "incremental": inc, "coverage": cov, "regime_split": split, "predictions": preds,
            "resid95": resid95, "data": data}


@_cache(max_entries=8)
def garch_results(mode, tickers, start, end, funding, faithful) -> dict:
    c = core_results(mode, tickers, start, end, funding, faithful)
    df, p = c["dataset"].df, c["params"]
    assets = list(tickers)[: p.garch_assets]
    params, vols, resid = dg.fit_garch_panel(df, assets)
    ew = dg.dcc_style_ewma_correlation(resid, p.ewma_lambda)
    regime, comp = dg.funding_stress_regime(df["funding_spread"], df["xccy_basis_proxy"], threshold=p.funding_z_threshold)
    comparison = dg.regime_conditioned_comparison(ew["avg_corr"], vols, regime)
    rtest = dg.regime_difference_test(ew["avg_corr"], regime)
    return {"assets": assets, "params": params, "cond_vol": vols, "std_resid": resid, "ewma": ew, "regime": regime,
            "funding_composite": comp, "comparison": comparison, "regime_test": rtest}


@_cache(max_entries=4)
def dcc_qmle_results(mode, tickers, start, end, funding, faithful) -> dict:
    """Extension: genuine DCC(1,1) and funding-regime DCC with LR test (several seconds)."""
    g = garch_results(mode, tickers, start, end, funding, faithful)
    base = dg.fit_dcc(g["std_resid"])
    regd = dg.fit_dcc(g["std_resid"], g["regime"])
    return {"dcc": {k: v for k, v in base.items() if k != "Rs"}, "regime_dcc": {k: v for k, v in regd.items() if k != "Rs"},
            "lr": dg.lr_test(base, regd), "last_R": pd.DataFrame(base["Rs"][-1], index=base["assets"], columns=base["assets"])}


@_cache(max_entries=8)
def har_results(mode, tickers, start, end, funding, faithful) -> dict:
    c = core_results(mode, tickers, start, end, funding, faithful)
    mkt = c["dataset"].df[list(tickers)].mean(axis=1)
    model, pers, data = hr.fit_har_rv(mkt)
    hac = hr.har_hac(data)
    oos, metrics = hr.oos_forecast(mkt)
    coef = pd.DataFrame({"coef": model.params, "t_ols": model.tvalues, "p_ols": model.pvalues,
                         "t_hac": hac.tvalues, "p_hac": hac.pvalues})
    return {"coef": coef, "persistence": pers, "r2": model.rsquared, "fitted": pd.DataFrame(
        {"RV": data["RV"], "fitted": model.fittedvalues}), "oos": oos, "metrics": metrics,
            "ljung_box": hr.residual_diagnostics(model), "n_obs": int(model.nobs)}


@_cache(max_entries=8)
def bootstrap_results(mode, tickers, start, end, funding, faithful) -> dict:
    c = core_results(mode, tickers, start, end, funding, faithful)
    df, p = c["dataset"].df, c["params"]
    table = bc.precrisis_table(df[list(tickers)], c["windows"], p.calm_baseline, p.boot_n, p.boot_block, p.boot_seed)
    return {"table": table}


@_cache(max_entries=4)
def bootstrap_band(mode, tickers, start, end, funding, step: int = 20) -> pd.DataFrame:
    ds = load_dataset(mode, tickers, start, end, funding)
    return bc.rolling_bootstrap_band(ds.df[list(tickers)], 60, step, 200, 5, 7)


@_cache(max_entries=4)
def var_backtest_results(mode, tickers, start, end, funding, faithful) -> dict:
    c = core_results(mode, tickers, start, end, funding, faithful)
    p = c["params"]
    mkt = c["signals"]["mkt_return"]
    hist = vm.historical_var(mkt, p.var_window, p.var_conf, faithful=False)
    par = vm.parametric_var(mkt, p.var_window, p.var_conf)
    bt_h = vm.backtest_var(mkt, hist, p.var_conf)
    bt_p = vm.backtest_var(mkt, par, p.var_conf)
    table = pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk != "breaches_series"}
                          for k, v in {"Historical 99% (lagged)": bt_h, "Gaussian 99% (lagged)": bt_p}.items()}).T
    return {"table": table, "var_hist": hist, "var_param": par, "mkt": mkt}


@_cache(max_entries=4)
def cascade_results(mode, tickers, start, end, funding, faithful, max_lag: int = 5) -> dict:
    c = core_results(mode, tickers, start, end, funding, faithful)
    panel = cascade_panel(c["dataset"].df, list(tickers), c["signals"], c["sri"])
    return {"panel": panel, "granger": granger_matrix(panel, max_lag), "lead_lag": lead_lag_matrix(panel)}


@_cache(max_entries=4)
def spectrum_results(mode, tickers, start, end, funding, step: int = 5) -> dict:
    ds = load_dataset(mode, tickers, start, end, funding)
    return eigen_spectrum(ds.df[list(tickers)], 60, step)


@_cache(max_entries=2)
def sensitivity_results(mode, tickers, start, end, funding, faithful) -> pd.DataFrame:
    ds = load_dataset(mode, tickers, start, end, funding)
    return sensitivity_grid(ds.df[list(tickers)], ds.df["credit_spread"], faithful=faithful_of(faithful))


def run_full_analysis(mode, tickers, start, end, funding, faithful) -> dict:
    """Everything needed for the eight-improvement assessment and the AI context."""
    c = core_results(mode, tickers, start, end, funding, faithful)
    g = garch_results(mode, tickers, start, end, funding, faithful)
    q = quantile_results(mode, tickers, start, end, funding, faithful)
    b = bootstrap_results(mode, tickers, start, end, funding, faithful)
    cas = cascade_results(mode, tickers, start, end, funding, faithful)
    bundle = {**c, "regime_test": g["regime_test"], "regime_comparison": g["comparison"],
              "bootstrap_table": b["table"], "granger": cas["granger"],
              "qr_incremental": q["incremental"].loc[0.95].to_dict() if 0.95 in q["incremental"].index else {}}
    bundle["improvements"] = evaluate_improvements(bundle)
    return bundle
