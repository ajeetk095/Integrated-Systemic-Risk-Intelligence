import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics.scenario_engine import PRESETS, Shock, run_scenario
from src.services.export_service import metadata_block, to_csv_bytes
from src.visualization import charts as ch
from src.visualization.page_assistant import page_assistant
from src.visualization.dashboards import fmt, load_core, page_setup, sidebar, status_banner
from src.visualization.profile import profile_footer

page_setup("Scenario Analysis", "🧪")
sel = sidebar()
st.title("Scenario Analysis & Stress Testing")
st.markdown("<div class='banner sim'><b>SIMULATION.</b> Outputs on this page are hypothetical results of user-defined shocks "
            "pushed through the documented model chain. They are not observed data and not forecasts.</div>",
            unsafe_allow_html=True)
b = load_core(sel)
if b is None:
    st.stop()
status_banner(b)
p = b["params"]

preset = st.selectbox("Preset", list(PRESETS))
base = PRESETS[preset]
c = st.columns(3)
vol = c[0].slider("Volatility multiplier (×)", 0.5, 5.0, float(base.vol_multiplier), 0.1)
corr = c[1].slider("Correlation shift (Δρ, all pairs)", -0.5, 0.6, float(base.corr_shift), 0.05)
credit = c[2].slider("Credit spread widening (bp)", -100, 600, int(base.credit_bp), 10)
c = st.columns(3)
fund = c[0].slider("Funding spread shock (bp)", -50, 400, int(base.funding_bp), 10)
rates = c[1].slider("Interest-rate shock (bp)", -300, 300, 0, 25)
pt = c[2].slider("Rates → funding pass-through (assumption)", 0.0, 1.0, 0.0, 0.05,
                 help="Rates are not a variable in the estimated models. Only this explicit assumption links them to funding.")
shock = Shock(vol, corr, credit, fund, rates, pt)

res = run_scenario(b["dataset"].df, list(sel.tickers), b["sri"], b["signals"], shock, p)
bs, sh = res["baseline"], res["shocked"]
st.subheader(f"Result (scenario applied to {res['as_of']})")
m = st.columns(5)
m[0].metric("SRI", fmt(sh["SRI"], "{:.2f}"), f"{sh['SRI'] - bs['SRI']:+.2f} vs current")
m[1].metric("Absorption Ratio", fmt(sh["AR"]), f"{sh['AR'] - bs['AR']:+.3f}")
m[2].metric("Avg correlation", fmt(sh["avg_corr"], "{:.2f}"), f"{sh['avg_corr'] - bs['avg_corr']:+.2f}")
m[3].metric("99% 1-day VaR (eq. weight)", fmt(sh["VaR99_1d_eqw"], "{:.2%}"), f"{(sh['VaR99_1d_eqw'] - bs['VaR99_1d_eqw'])*100:+.2f} pp",
            delta_color="inverse")
m[4].metric("Channels active", f"{sh['n_channels_active']} / 3", f"{sh['n_channels_active'] - bs['n_channels_active']:+d}",
            delta_color="inverse")
if sh["integrated_warning"]:
    st.error("Under this scenario the integrated system would issue a warning (≥ 2 channels).")
else:
    st.success("Under this scenario the integrated system would not issue a warning.")

ch_tab = pd.DataFrame({
    "Channel": ["1 · Correlation × credit SRI", "2 · Credit × correlation", "3 · Funding regime"],
    "Scenario value": [f"SRI {sh['SRI']:.2f} vs thr {sh['SRI_threshold']:.2f}",
                       f"credit z {sh['credit_signal_z']:.2f} (>{p.channel2_credit_z}), corr z {sh['corr_z']:.2f} (>{p.channel2_corr_z})",
                       f"composite z {sh['funding_composite_z']:.2f} (>{p.funding_z_threshold})"],
    "Active": [sh["channel_1"], sh["channel_2"], sh["channel_3"]]})
st.dataframe(ch_tab, hide_index=True, width="stretch")

fig = go.Figure()
labels = ["SRI", "AR × 10", "Avg corr × 10", "VaR99 (%)"]
fig.add_bar(x=labels, y=[bs["SRI"], bs["AR"] * 10, bs["avg_corr"] * 10, bs["VaR99_1d_eqw"] * 100], name="Current", marker_color=ch.ACCENT)
fig.add_bar(x=labels, y=[sh["SRI"], sh["AR"] * 10, sh["avg_corr"] * 10, sh["VaR99_1d_eqw"] * 100], name="Scenario", marker_color=ch.BAD)
st.plotly_chart(ch.style(fig, "Current vs scenario", "Scaled for display (AR and correlation ×10)", 360), width="stretch")

st.markdown("**Scenario methodology & assumptions**")
for a in res["assumptions"]:
    st.markdown(f"- {a}")
out = pd.DataFrame({"current": pd.Series(bs), "scenario": pd.Series({k: v for k, v in sh.items()})})
meta = metadata_block("Scenario analysis (SIMULATED)", f"scenario as of {res['as_of']}", list(sel.tickers),
                      b["dataset"].source_label, "Simulated scenario", "src/analytics/scenario_engine.py", res["assumptions"])
st.download_button("Export scenario (CSV)", to_csv_bytes(out, meta), "scenario_analysis.csv", "text/csv")

page_assistant("scenario", b)
profile_footer()
