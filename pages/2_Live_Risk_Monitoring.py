import numpy as np
import pandas as pd
import streamlit as st

from src.services import model_service as ms
from src.utils.config import TICKER_NAMES
from src.visualization import charts as ch
from src.visualization.page_assistant import page_assistant
from src.visualization.dashboards import date_window_slider, load_core, page_setup, show_data, sidebar, status_banner
from src.visualization.profile import profile_footer

page_setup("Live Risk Monitoring", "📈")
sel = sidebar()
st.title("Live Risk Monitoring")
b = load_core(sel)
if b is None:
    st.stop()
status_banner(b)

df, A, sig, sri = b["dataset"].df, list(sel.tickers), b["signals"], b["sri"]
c1, c2 = st.columns([2, 1])
with c1:
    lo, hi = date_window_slider(df.index, "live_win", default_years=5)
with c2:
    assets = st.multiselect("Assets to display", A, default=A[:4], format_func=lambda t: f"{t} — {TICKER_NAMES.get(t, t)}")
    run_models = st.toggle("Run eigen-spectrum model", value=True, help="Rolling eigen-decomposition (step 5 days).")

tabs = st.tabs(["Volatility", "Credit & funding", "Correlation", "PCA eigenvalues", "Systemic risk & regimes", "Optional live series"])

with tabs[0]:
    vol = df[assets].rolling(21).std().mul(np.sqrt(252)) if assets else pd.DataFrame()
    vol["Equal-weight portfolio"] = sig["mkt_return"].rolling(21).std() * np.sqrt(252)
    st.plotly_chart(ch.lines(vol.loc[lo:hi], "Realized volatility (21-day, annualized)", "Annualized volatility"),
                    width="stretch")
    aux = b["dataset"].aux
    if aux is not None and "VIXCLS" in aux:
        st.plotly_chart(ch.lines(aux[["VIXCLS"]].loc[lo:hi], "CBOE VIX (implied volatility)", "Index points", "FRED VIXCLS"),
                        width="stretch")
    show_data(vol.loc[lo:hi], key="volatility")

with tabs[1]:
    cf = df[["credit_spread", "quality_spread", "funding_spread", "xccy_basis_proxy"]].loc[lo:hi]
    st.plotly_chart(ch.stacked_panels(cf, "Credit spreads and funding stress",
                                      {"credit_spread": "%", "quality_spread": "%", "funding_spread": "%",
                                       "xccy_basis_proxy": "proxy units"}), width="stretch")
    st.caption("credit_spread: IG credit spread · quality_spread: lower − higher grade · funding_spread: bank funding over bills · "
               "xccy_basis_proxy: notebook proxy derived from the quality spread (not market basis data). "
               + " · ".join(b["dataset"].notes))
    show_data(cf, key="credit_funding")

with tabs[2]:
    st.plotly_chart(ch.lines(sig[["avg_corr"]].loc[lo:hi].rename(columns={"avg_corr": "60d average pairwise correlation"}),
                             "Average pairwise correlation", "Correlation"), width="stretch")
    opts = [d for d in df.loc[lo:hi].index if d >= df.index[min(59, len(df) - 1)]]
    if not opts:
        st.info("Select a longer display window to inspect the correlation matrix.")
        st.stop()
    end_date = st.select_slider("Correlation matrix as of", options=opts, value=opts[-1],
                                format_func=lambda x: x.strftime("%Y-%m-%d"))
    win = df[A].loc[:end_date].iloc[-60:]
    st.plotly_chart(ch.heatmap(win.corr(), "Correlation matrix (60 trading days)",
                               f"{win.index[0].date()} → {win.index[-1].date()}"), width="stretch")
    show_data(win.corr(), "Inspect correlation matrix", key="corr_matrix")

with tabs[3]:
    if run_models:
        with st.spinner("Rolling eigen-decomposition…"):
            spec = ms.spectrum_results(*sel.data_args, step=5)
        ev = spec["explained_variance"].loc[lo:hi]
        st.plotly_chart(ch.lines(ev[["PC1", "PC2", "PC3"]], "Explained variance share of leading principal components",
                                 "Share of total variance", "60-day windows, step 5 days"), width="stretch")
        st.plotly_chart(ch.lines(sri[["AR"]].loc[lo:hi], "Absorption Ratio (top 20% components)", "Absorption Ratio"),
                        width="stretch")
        st.plotly_chart(ch.lines(spec["pc1_stability"].loc[lo:hi].to_frame(), "Dominant-component stability",
                                 "|cos(PC1_t, PC1_t−5)|", "Drops indicate a change in the dominant risk factor"),
                        width="stretch")
        show_data(spec["eigenvalues"].loc[lo:hi], "Inspect eigenvalues", key="eigenvalues")
    else:
        st.info("Eigen-spectrum model is switched off.")

with tabs[4]:
    st.plotly_chart(ch.sri_chart(sri.loc[lo:hi]), width="stretch")
    reg = sig[["funding_composite_z"]].loc[lo:hi].rename(columns={"funding_composite_z": "Funding composite z"})
    fig = ch.lines(reg, "Funding-stress regime indicator", "z-score units", "Regime = 1 when composite > 1")
    fig.add_hline(y=1.0, line=dict(color=ch.WARN, dash="dot"))
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(ch.risk_timeline(b["indicators"].loc[lo:hi]), width="stretch")

with tabs[5]:
    st.write("Latest ICE BofA OAS (FRED serves only the last 3 years), Treasury yields, policy rate and NFCI. "
             "Downloaded on demand; not used by the estimated models.")
    if sel.mode == ms.MODE_SIM:
        st.info("Not available in simulated mode.")
    elif st.button("Fetch optional live series"):
        from src.data.fred_data import fetch_many
        from src.utils.config import LIVE_FRED

        start = str((pd.Timestamp.today() - pd.Timedelta(days=3 * 365)).date())
        with st.spinner("Downloading from FRED…"):
            live, metas, errs = fetch_many(LIVE_FRED, start, str(pd.Timestamp.today().date()))
        if errs:
            st.warning("Unavailable: " + ", ".join(errs))
        if not live.empty:
            spread = live[[c for c in ["BAMLC0A0CM", "BAMLH0A0HYM2"] if c in live]].dropna(how="all")
            if len(spread.columns):
                st.plotly_chart(ch.lines(spread, "ICE BofA option-adjusted spreads", "Percent", crises=False), width="stretch")
            rates = live[[c for c in ["DGS10", "DGS2", "DFF"] if c in live]].dropna(how="all")
            if len(rates.columns):
                st.plotly_chart(ch.lines(rates, "Treasury yields and effective fed funds", "Percent", crises=False), width="stretch")
            if "NFCI" in live:
                st.plotly_chart(ch.lines(live[["NFCI"]].dropna(), "Chicago Fed NFCI (weekly)", "Index (0 = average)", crises=False),
                                width="stretch")
            st.dataframe(pd.DataFrame([m.to_dict() for m in metas])[["identifier", "name", "status", "last_obs", "retrieved_at"]],
                         hide_index=True, width="stretch")

page_assistant("live", b)
profile_footer()
