import pandas as pd
import streamlit as st

from src.models.model_diagnostics import adf_table, distribution_table, garch_residual_tests
from src.services import model_service as ms
from src.services.export_service import metadata_block, to_excel_bytes, to_pdf_bytes
from src.visualization import charts as ch
from src.visualization.page_assistant import page_assistant
from src.visualization.dashboards import load_core, page_setup, sidebar, status_banner
from src.visualization.profile import profile_footer

page_setup("Model Diagnostics", "🔬")
sel = sidebar()
st.title("Model Diagnostics & Validation")
b = load_core(sel)
if b is None:
    st.stop()
status_banner(b)
df, A, p = b["dataset"].df, list(sel.tickers), b["params"]

tabs = st.tabs(["Eight improvements", "Parameters & windows", "Data diagnostics", "GARCH residuals",
                "VaR backtesting", "HAR-RV accuracy", "Export"])

with tabs[0]:
    st.markdown("Each improvement is a hypothesis with a pre-declared test. **Verdicts are computed from the numbers** and change "
                "with the data source and settings — they are not hardcoded.")
    with st.spinner("Running full analysis (GARCH, quantile regression, bootstrap, Granger)…"):
        full = ms.run_full_analysis(*sel.args)
    colors = {"Demonstrated": "🟢", "Partially demonstrated": "🟡", "Not demonstrated": "🔴", "Inconclusive": "⚪"}
    for imp in full["improvements"]:
        with st.expander(f"{colors[imp['verdict']]} {imp['n']}. {imp['title']} — {imp['verdict']}"):
            st.markdown(f"**Problem:** {imp['problem']}  \n**Integrated approach:** {imp['approach']}  \n"
                        f"**Evidence:** {imp['evidence']}  \n**Conventional comparison:** {imp['conventional']}  \n"
                        f"**Limitation:** {imp['limitation']}")
    st.session_state["full_bundle_key"] = sel.args

with tabs[1]:
    st.markdown("**Model parameters in use**")
    st.dataframe(pd.Series({k: str(v) for k, v in p.__dict__.items() if k != "extra"}, name="value"), width="stretch")
    st.markdown(f"**Estimation sample:** {df.index.min().date()} → {df.index.max().date()} · {len(df):,} trading days · "
                f"assets: {', '.join(A)}")
    st.markdown("**Windows:** AR & correlation 60 d · z-scores 252 d (min 84/100) · SRI threshold 252 d · VaR 250 d · "
                "credit speed 10 d · QR train/test 70/30 time-ordered · HAR expanding OOS from 70%, refit every 21 d.")

with tabs[2]:
    st.markdown("**Stationarity (ADF)** — returns should be stationary; spread *levels* typically are not, which is why "
                "the models use z-scores and changes.")
    st.dataframe(adf_table(df[A + ["credit_spread", "quality_spread", "funding_spread"]]).style.format(precision=4),
                 width="stretch")
    st.markdown("**Return distributions** — fat tails (excess kurtosis) motivate quantile and tail-based methods.")
    st.dataframe(distribution_table(df[A]).style.format(precision=4), width="stretch")
    st.markdown("**Data quality report**")
    st.dataframe(b["dataset"].quality, width="stretch")
    for i in b["dataset"].return_issues:
        st.warning(i)

with tabs[3]:
    with st.spinner("GARCH…"):
        g = ms.garch_results(*sel.args)
    st.markdown("If GARCH(1,1) captures volatility clustering, squared standardized residuals should show **no remaining "
                "autocorrelation** (high Ljung-Box/ARCH-LM p-values). Kurtosis > 3 means Gaussian innovations understate tails.")
    st.dataframe(garch_residual_tests(g["std_resid"]).style.format(precision=4), width="stretch")
    st.dataframe(g["params"].style.format(precision=4), width="stretch")

with tabs[4]:
    with st.spinner("Backtesting VaR…"):
        v = ms.var_backtest_results(*sel.args)
    st.markdown("Kupiec POF tests the breach *rate* (expected 1%); Christoffersen tests whether breaches *cluster*. "
                "Clustered breaches (low independence p-value) mean the VaR reacts too slowly — the core weakness the integrated "
                "system targets. Both VaRs here are lagged one day (point-in-time).")
    show = v["table"][["n", "breaches", "expected", "breach_rate", "LR_pof", "p_value", "pi0", "pi1", "LR_ind",
                       "p_value_ind", "LR_cc", "p_value_cc", "basel_zone_last_250"]]
    st.dataframe(show, width="stretch")
    plot = pd.DataFrame({"Equal-weight return": v["mkt"], "−Historical VaR 99%": -v["var_hist"], "−Gaussian VaR 99%": -v["var_param"]})
    st.plotly_chart(ch.lines(plot.dropna(), "Returns vs VaR thresholds", "Daily log return"), width="stretch")

with tabs[5]:
    with st.spinner("HAR-RV…"):
        h = ms.har_results(*sel.args)
    st.dataframe(h["metrics"].style.format({"RMSE": "{:.3e}", "QLIKE": "{:.4f}"}), width="stretch", hide_index=True)
    st.markdown("**Ljung-Box on HAR residuals**")
    st.dataframe(h["ljung_box"], width="stretch")
    err = (h["oos"]["RV"] - h["oos"]["HAR_forecast_floored"]).to_frame("Forecast error (RV − forecast)")
    st.plotly_chart(ch.lines(err, "HAR-RV out-of-sample forecast errors", "Variance units"), width="stretch")

with tabs[6]:
    st.markdown("Export the diagnostics and evaluation with full metadata (timestamp, period, sources, methodology, limitations).")
    if st.button("Build export files"):
        with st.spinner("Assembling…"):
            full = ms.run_full_analysis(*sel.args)
            q = ms.quantile_results(*sel.args)
            v = ms.var_backtest_results(*sel.args)
        meta = metadata_block("Integrated systemic risk — diagnostics", f"{sel.start} to {sel.end}", A,
                              b["dataset"].source_label, b["dataset"].status.value,
                              "See documentation/MODEL_DOCUMENTATION.md", [f"faithful mode = {p.faithful}"])
        imp = pd.DataFrame(full["improvements"]).set_index("n")
        tables = {"Lead times": full["lead_table"], "Evaluation": full["evaluation"], "Eight improvements": imp[["title", "verdict", "evidence"]],
                  "Quantile regression": q["table"], "VaR backtest": v["table"].drop(columns=[], errors="ignore"),
                  "Bootstrap": full["bootstrap_table"], "Indicators": b["indicators"].dropna().tail(500)}
        st.download_button("Download Excel workbook", to_excel_bytes(tables, meta), "systemic_risk_diagnostics.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        pdf_tables = {k: t for k, t in tables.items() if k != "Indicators"}
        st.download_button("Download PDF summary", to_pdf_bytes("Systemic Risk Intelligence — Diagnostics Summary", meta, pdf_tables),
                           "systemic_risk_diagnostics.pdf", "application/pdf")

page_assistant("diagnostics", b)
profile_footer()
