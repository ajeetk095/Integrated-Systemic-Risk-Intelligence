import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.models.pca_risk import static_pca
from src.services import model_service as ms
from src.visualization import charts as ch
from src.visualization.dashboards import date_window_slider, fmt, load_core, page_setup, show_data, sidebar, status_banner

page_setup("Systemic Risk Models", "🧮")
sel = sidebar()
st.title("Integrated Systemic Risk Model")
st.caption("Each component is shown separately, then combined. 'Notebook' = original methodology; 'Extension' = added in this platform.")
b = load_core(sel)
if b is None:
    st.stop()
status_banner(b)
df, A, sri = b["dataset"].df, list(sel.tickers), b["sri"]

tabs = st.tabs(["A · PCA Systemic Risk Indicator", "B · Quantile regression", "C · DCC-GARCH & funding stress",
                "HAR-RV", "Bootstrap correlation uncertainty"])

# ------------------------------------------------------------------ A
with tabs[0]:
    st.markdown("**Notebook method.** Absorption Ratio (Kritzman et al., 2011) on 60-day covariance, top ⌈0.2N⌉ components; "
                "SRI = z(AR)·(1+max(z(credit widening speed),0)); flag above the trailing 252-day 90th percentile. "
                "No free weights: credit can only amplify the correlation signal.")
    c = st.columns(4)
    last = sri.dropna(subset=["SRI"]).iloc[-1]
    c[0].metric("Absorption Ratio", fmt(last["AR"]))
    c[1].metric("AR z-score", fmt(last["AR_z"], "{:+.2f}"))
    c[2].metric("Credit widening z", fmt(last["credit_widening_z"], "{:+.2f}"))
    c[3].metric("SRI flag rate (full sample)", f"{sri['SRI_flag'].mean():.1%}")
    st.plotly_chart(ch.sri_chart(sri), use_container_width=True)
    st.plotly_chart(ch.stacked_panels(sri[["AR", "AR_z", "credit_widening_z"]].dropna(), "SRI inputs",
                                      {"AR": "share", "AR_z": "z", "credit_widening_z": "z"}, 560), use_container_width=True)
    st.markdown("**Static PCA for a chosen period** (eigenvalue structure and loadings)")
    lo, hi = date_window_slider(df.index, "pca_win", default_years=1)
    sub = df[A].loc[lo:hi]
    if len(sub) > len(A) + 5:
        p = static_pca(sub)
        cc = st.columns(2)
        cc[0].plotly_chart(ch.bar(p["explained"], "Explained variance by component", "Share of variance",
                                  f"{lo.date()} → {hi.date()}"), use_container_width=True)
        cc[1].plotly_chart(ch.heatmap(p["loadings"].iloc[:, :3], "Loadings on PC1–PC3", "Eigenvector weights", -1, 1, 380),
                           use_container_width=True)
    st.markdown("**Sensitivity analysis (Extension)** — robustness of the SRI to window, component share and threshold. "
                "Used to check stability, not to pick the best-looking parameters.")
    if st.button("Run sensitivity grid (27 configurations, ~20–40 s)"):
        with st.spinner("Recomputing SRI across parameter grid…"):
            grid = ms.sensitivity_results(*sel.args)
        st.dataframe(grid.style.format({"flag_rate": "{:.1%}", "corr_with_baseline_SRI": "{:.3f}"}), use_container_width=True)
    show_data(sri.dropna(subset=["SRI"]), key="sri")

# ------------------------------------------------------------------ B
with tabs[1]:
    st.markdown("**Notebook method.** CreditLoss(t→t+10) = β₀ + β₁·MktRet + β₂·AvgCorr + β₃·MktRet×AvgCorr, "
                "estimated at τ ∈ {0.90, 0.95, 0.99}. CreditLoss is the *forward* change in the quality spread, so predictors "
                "dated t forecast t→t+10 (no look-ahead). AvgCorr uses returns t−60…t−1.")
    with st.spinner("Estimating quantile regressions…"):
        q = ms.quantile_results(*sel.args)
    st.markdown("**Coefficients (Notebook)**")
    st.dataframe(q["table"].style.format("{:.4g}"), use_container_width=True)
    st.caption("p-values use iid quantile-regression standard errors; overlapping 10-day targets induce serial correlation, "
               "so they are optimistic.")
    st.markdown("**Out-of-sample incremental value of correlation (Notebook)** — time-ordered 70/30 split, pinball loss")
    st.dataframe(q["incremental"].style.format(precision=4), use_container_width=True)
    st.markdown("**Coverage by funding regime (Extension)** — share of actual losses above the predicted quantile; should ≈ 1−τ")
    st.dataframe(q["coverage"].style.format(precision=3), use_container_width=True)
    st.markdown("**Normal vs stressed estimation at τ = 0.95 (Extension)**")
    st.dataframe(q["regime_split"], use_container_width=True)
    st.plotly_chart(ch.scatter_actual_pred(q["predictions"]), use_container_width=True)
    st.plotly_chart(ch.lines(q["resid95"].to_frame("Residual (τ=0.95)"), "Residuals at τ = 0.95", "Percentage points"),
                    use_container_width=True)
    show_data(q["predictions"], key="quantile_predictions")

# ------------------------------------------------------------------ C
with tabs[2]:
    st.markdown("**Notebook method.** Gaussian GARCH(1,1) per asset (first 5 assets, SLSQP MLE) → EWMA(λ=0.94) correlation of "
                "standardized residuals → funding regime = 1 when z(funding spread) + z(−xccy proxy) > 1 → compare correlation "
                "and volatility across regimes. This is a regime *classification*, not a regime-switching estimator.")
    with st.spinner("Estimating GARCH(1,1) for each asset…"):
        g = ms.garch_results(*sel.args)
    st.markdown("**GARCH(1,1) parameters**")
    st.dataframe(g["params"].style.format(precision=4), use_container_width=True)
    c = st.columns([1.2, 1])
    c[0].markdown("**Regime-conditioned comparison (Notebook)**")
    c[0].dataframe(g["comparison"].style.format(precision=4), use_container_width=True)
    t = g["regime_test"]
    c[1].metric("Stress − normal avg correlation", fmt(t["diff_stress_minus_normal"], "{:+.3f}"),
                help="Moving-block bootstrap (block 20, 500 reps) — Extension")
    c[1].caption(f"95% CI [{fmt(t['ci_low'])}, {fmt(t['ci_high'])}] — "
                 + ("excludes zero." if t["ci_low"] > 0 or t["ci_high"] < 0 else "includes zero."))
    ewma = g["ewma"]["avg_corr"]
    fig = go.Figure()
    fig.add_scatter(x=ewma.index, y=ewma, name="EWMA DCC avg correlation", line=dict(color=ch.ACCENT, width=1.2))
    reg = g["regime"].reindex(ewma.index).fillna(0)
    fig.add_scatter(x=reg.index, y=reg * ewma.max(), name="Funding-stress regime", fill="tozeroy",
                    line=dict(width=0), fillcolor="rgba(245,184,65,0.15)")
    st.plotly_chart(ch.style(fig, "Dynamic correlation and funding-stress regime", "Shaded = regime 1", 400, "Correlation"),
                    use_container_width=True)
    st.plotly_chart(ch.lines(g["cond_vol"] * (252 ** 0.5), "GARCH conditional volatility (annualized)", "Annualized volatility"),
                    use_container_width=True)
    idx = st.select_slider("Dynamic correlation matrix as of", options=list(range(len(g["ewma"]["dates"]))),
                           value=len(g["ewma"]["dates"]) - 1, format_func=lambda i: str(g["ewma"]["dates"][i].date()))
    R = pd.DataFrame(g["ewma"]["corr_matrices"][idx], index=g["assets"], columns=g["assets"])
    st.plotly_chart(ch.heatmap(R, "EWMA-DCC correlation matrix", str(g["ewma"]["dates"][idx].date())), use_container_width=True)

    st.markdown("---\n**Extension: genuine DCC(1,1) and funding-regime DCC (QMLE)**  \n"
                "Qₜ = (1−aₛ−bₛ)Q̄ + aₛ zₜ₋₁zₜ₋₁′ + bₛ Qₜ₋₁, with s = observed funding regime at t−1. "
                "A likelihood-ratio test (2 df) checks whether funding stress changes correlation dynamics.")
    if st.button("Estimate DCC models (~20–60 s)"):
        with st.spinner("Maximising DCC quasi-likelihoods…"):
            d = ms.dcc_qmle_results(*sel.args)
        cc = st.columns(3)
        cc[0].write("**DCC(1,1)**")
        cc[0].json({k: round(float(v), 5) for k, v in d["dcc"]["params"].items()} | {"loglik": round(d["dcc"]["loglik"], 2)})
        cc[1].write("**Funding-regime DCC**")
        cc[1].json({k: round(float(v), 5) for k, v in d["regime_dcc"]["params"].items()} | {"loglik": round(d["regime_dcc"]["loglik"], 2)})
        cc[2].write("**LR test**")
        cc[2].json({k: (round(float(v), 6) if isinstance(v, float) else v) for k, v in d["lr"].items()})
        st.caption("Interpretation: p < 0.05 means the regime-dependent dynamics fit significantly better. Optimiser: "
                   "Nelder–Mead; convergence flags: " f"{d['dcc']['converged']}, {d['regime_dcc']['converged']}.")
        comp = pd.DataFrame({"DCC(1,1)": d["dcc"]["avg_corr"], "Funding-regime DCC": d["regime_dcc"]["avg_corr"],
                             "EWMA (notebook)": ewma})
        st.plotly_chart(ch.lines(comp, "Average correlation: DCC variants", "Correlation"), use_container_width=True)

# ------------------------------------------------------------------ HAR
with tabs[3]:
    st.markdown("**Notebook method.** HAR-RV (Corsi, 2009) on the equal-weighted portfolio: RVₜ = β₀ + β_d RV₍t−1₎ + β_w RV_w + β_m RV_m, "
                "RV = squared daily return. **Extensions:** HAC standard errors, expanding-window out-of-sample forecasts vs a naive "
                "RV_m benchmark, and high-volatility subsample.")
    with st.spinner("Fitting HAR-RV…"):
        h = ms.har_results(*sel.args)
    c = st.columns(3)
    c[0].metric("Persistence β_d+β_w+β_m", fmt(h["persistence"], "{:.4f}"))
    c[1].metric("R²", fmt(h["r2"], "{:.3f}"))
    c[2].metric("Observations", f"{h['n_obs']:,}")
    st.dataframe(h["coef"].style.format(precision=4), use_container_width=True)
    st.markdown("**Out-of-sample forecast accuracy (lower is better)**")
    st.dataframe(h["metrics"].style.format({"RMSE": "{:.3e}", "QLIKE": "{:.4f}"}), use_container_width=True, hide_index=True)
    o = h["oos"][["RV", "HAR_forecast_floored", "naive_RV_m"]].rename(columns={"HAR_forecast_floored": "HAR forecast"})
    st.plotly_chart(ch.lines(o ** 0.5 * (252 ** 0.5), "Realized vs forecast volatility (OOS, annualized √RV)", "Annualized volatility"),
                    use_container_width=True)
    show_data(h["oos"], key="har_oos")

# ------------------------------------------------------------------ Bootstrap
with tabs[4]:
    st.markdown("**Notebook method.** Moving-block bootstrap (block 5, 1,000 replications, seed 7) of the average pairwise "
                "correlation in the 60 trading days before each stress window, versus a calm baseline (Q1 2014). "
                "Non-overlapping intervals are suggestive, not a formal test.")
    with st.spinner("Bootstrapping…"):
        bt = ms.bootstrap_results(*sel.args)
    if len(bt["table"]):
        st.dataframe(bt["table"].style.format(precision=4), use_container_width=True)
        st.plotly_chart(ch.ci_chart(bt["table"], "Pre-crisis correlation vs calm baseline", "95% block-bootstrap intervals"),
                        use_container_width=True)
    else:
        st.info("No stress windows or calm baseline inside the selected period.")
    st.markdown("**Rolling uncertainty band (Extension)**")
    if st.button("Compute rolling bootstrap band (~10–30 s)"):
        with st.spinner("Rolling bootstrap…"):
            band = ms.bootstrap_band(*sel.data_args, step=20)
        st.plotly_chart(ch.band_chart(band, "Average correlation with 95% bootstrap band"), use_container_width=True)
        st.caption(f"Median CI width {band['ci_high'].sub(band['ci_low']).median():.3f}: correlation shifts smaller than this "
                   "cannot be distinguished from estimation noise.")
