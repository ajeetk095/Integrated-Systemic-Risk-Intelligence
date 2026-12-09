import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics.risk_metrics import ESCALATION, key_developments
from src.services import model_service as ms
from src.utils.config import DEFAULT_PARAMS, PARAM_SPECS, RISK_COLORS
from src.utils.formatting import ordinal
from src.utils.validation import ValidationError
from src.visualization import charts as ch
from src.visualization.page_assistant import page_assistant
from src.visualization.dashboards import card, date_window_slider, fmt, load_core, page_setup, risk_pill, show_data, sidebar, status_banner
from src.visualization.profile import profile_footer

page_setup("Executive Dashboard", "📊")
sel = sidebar()
st.title("Executive Risk Dashboard")
b = load_core(sel)
if b is None:
    st.stop()
status_banner(b)

ind = b["indicators"].dropna(subset=["SRI"])
if ind.empty:
    st.warning("Not enough history in the selected range to compute the SRI (needs ~150 trading days of warm-up).")
    st.stop()
last, d = ind.iloc[-1], ind.index[-1]
sri_row = b["sri"].loc[d]
level = str(last["risk_level"])

# ---------------- headline row
st.markdown(f"### Systemic risk level: {risk_pill(level)} <span class='small-muted'>as of {d.date()}</span>",
            unsafe_allow_html=True)
c = st.columns(6)
c[0].markdown(card("Systemic Risk Indicator", fmt(last["SRI"], "{:.2f}"),
                   f"threshold {fmt(sri_row['SRI_threshold'], '{:.2f}')} · {ordinal(last['SRI_pct']*100)} pct"),
              unsafe_allow_html=True)
c[1].markdown(card("Channels active", f"{int(last['n_channels_active'])} / 3", "≥2 = integrated warning",
                   RISK_COLORS.get(level)), unsafe_allow_html=True)
c[2].markdown(card("Credit stress", fmt(last["credit_spread"], "{:.2f}%"), f"{ordinal(last['credit_pct']*100)} pct (credit spread)"),
              unsafe_allow_html=True)
c[3].markdown(card("Funding stress", fmt(last["funding_composite_z"], "{:+.2f} z"), f"spread at {ordinal(last['funding_pct']*100)} pct"),
              unsafe_allow_html=True)
c[4].markdown(card("Market volatility", fmt(last["volatility_ann"], "{:.1%}"), f"21d ann. · {ordinal(last['volatility_pct']*100)} pct"),
              unsafe_allow_html=True)
c[5].markdown(card("Correlation stress", fmt(last["avg_corr"], "{:.2f}"), f"60d avg pairwise · {ordinal(last['correlation_pct']*100)} pct"),
              unsafe_allow_html=True)
st.caption("Percentiles are point-in-time (expanding history up to each date), so no future data is used.")

# ---------------- warnings + summary
left, right = st.columns([1.15, 1])
with left:
    st.subheader("Executive summary")
    sig_last = b["signals"].loc[d]
    active = [n for k, n in [("channel_1_correlation_credit_SRI", "correlation × credit SRI"),
                             ("channel_2_credit_loss_x_correlation", "credit deterioration with correlation convergence"),
                             ("channel_3_funding_stress_regime", "funding-stress regime")] if bool(sig_last[k])]
    contrib_corr, contrib_cred = sri_row["contrib_correlation"], sri_row["contrib_credit_amplification"]
    st.markdown(
        f"- The integrated system classifies conditions as **{level}** with **{len(active)} of 3** channels active"
        + (f": {', '.join(active)}." if active else ".")
        + f"\n- The SRI of **{fmt(last['SRI'], '{:.2f}')}** is {'above' if bool(sri_row['SRI_flag']) else 'below'} its rolling "
        f"90th-percentile threshold ({fmt(sri_row['SRI_threshold'], '{:.2f}')}). Correlation term {fmt(contrib_corr, '{:+.2f}')}, "
        f"credit amplification {fmt(contrib_cred, '{:+.2f}')}."
        f"\n- Traditional 99% VaR benchmark: {'**breach today**' if bool(sig_last['traditional_VaR_flag']) else 'no breach today'}."
        f"\n- Recommended escalation: {ESCALATION[level]}"
    )
    st.caption("Monitoring guidance only — not an investment recommendation.")
with right:
    st.subheader("Notifications")
    if level in ("High", "Critical"):
        active = ind["n_channels_active"] >= 2
        inactive_days = active.index[~active]
        # first day of the current uninterrupted run of >=2 active channels
        run_start = active.index[active.index > inactive_days[-1]][0] if len(inactive_days) else active.index[0]
        st.error(f"**{level} systemic stress** — integrated warning (≥2 channels) active since {run_start.date()}.")
    elif level == "Elevated":
        st.warning("**Elevated** — one channel active. Monitor for corroboration.")
    else:
        st.success("No channel active. Conditions classified as Normal.")
    st.markdown("**Key developments (last 21 trading days)**")
    for k in key_developments(ind):
        st.markdown(f"- {k}")

# ---------------- gauges
g = st.columns(5)
for col, (k, lab) in zip(g, [("SRI_pct", "Systemic risk"), ("credit_pct", "Credit"), ("funding_pct", "Funding"),
                             ("volatility_pct", "Volatility"), ("correlation_pct", "Correlation")]):
    col.plotly_chart(ch.gauge(last[k], lab), width="stretch", config={"displayModeBar": False})

# ---------------- history
st.subheader("Historical risk trend")
lo, hi = date_window_slider(ind.index, "exec_win", default_years=3)
o1, o2, o3, o4 = st.columns(4)
show_flags = o1.toggle("Flag markers", value=True, key="exec_flags", help="Mark days the SRI is above its rolling threshold.")
show_shade = o2.toggle("Crisis shading", value=True, key="exec_shade", help="Shade the named historical crisis windows.")
show_slider = o3.toggle("Range slider", value=True, key="exec_rs")
res = o4.selectbox("Timeline resolution", ["Auto", "Daily", "Weekly (max)"], key="exec_res",
                   help="Weekly (max) shows the worst level in each week, which stays readable over long windows.")
st.plotly_chart(ch.sri_chart(b["sri"].loc[lo:hi], show_flags=show_flags, show_shading=show_shade, range_slider=show_slider), width="stretch")
st.plotly_chart(ch.risk_timeline(ind.loc[lo:hi], resolution=res), width="stretch")

contrib = b["sri"].loc[lo:hi, ["contrib_correlation", "contrib_credit_amplification"]].dropna()
fig = go.Figure()
fig.add_scatter(x=contrib.index, y=contrib["contrib_correlation"], name="Correlation term z(AR)", stackgroup="one",
                line=dict(width=0.5, color=ch.ACCENT))
fig.add_scatter(x=contrib.index, y=contrib["contrib_credit_amplification"], name="Credit amplification z(AR)·cw⁺",
                stackgroup="one", line=dict(width=0.5, color=ch.WARN))
st.plotly_chart(ch.style(fig, "SRI attribution: correlation vs credit amplification",
                         "Exact additive split of SRI = z(AR) + z(AR)·max(z(cw),0)", 340, "SRI units"), width="stretch")
show_data(ind.loc[lo:hi], key="executive_indicators")

# ---------------- simulation: alternative parameter set
st.subheader("Simulation: try an alternative parameter set")
with st.expander("Compare the current results with a different model setting", expanded=False):
    st.caption("This re-runs the real model on the same data with the parameters you choose below — it does not invent values. "
               "Your sidebar settings stay as the baseline. Parameters are validated against fixed bounds.")
    base = dict(sel.overrides)
    with st.form("exec_sim_form"):
        cols = st.columns(4)
        alt = {}
        for col, name in zip(cols, ["sri_threshold_q", "ar_window", "funding_z_threshold", "min_channels"]):
            label, lo_, hi_, step, hlp = PARAM_SPECS[name]
            dflt = base.get(name, getattr(DEFAULT_PARAMS, name))
            alt[name] = col.slider(label, lo_, hi_, type(lo_)(dflt) if isinstance(lo_, int) else float(dflt), step, help=hlp,
                                   key=f"sim_{name}")
        run = st.form_submit_button("Run simulation", width="stretch")
    if run:
        merged = {**base, **alt}
        ov = tuple(sorted((k, v) for k, v in merged.items() if v != getattr(DEFAULT_PARAMS, k)))
        try:
            with st.spinner("Re-running the model…"):
                alt_b = ms.core_results(sel.mode, sel.tickers, sel.start, sel.end, sel.funding,
                                        (sel.faithful, ov) if ov else sel.faithful)
            st.session_state["pa_exec_sim"] = {"sri": alt_b["sri"], "ind": alt_b["indicators"], "alt": alt}
        except (ValidationError, ValueError) as exc:
            st.error(f"Simulation could not run: {exc}")
    sim = st.session_state.get("pa_exec_sim")
    if sim is not None:
        a_sri, a_ind = sim["sri"].loc[lo:hi], sim["ind"].dropna(subset=["SRI"])
        f2 = go.Figure()
        f2.add_scatter(x=b["sri"].loc[lo:hi].index, y=b["sri"].loc[lo:hi, "SRI"], name="Baseline SRI", line=dict(color=ch.ACCENT, width=1.4))
        f2.add_scatter(x=a_sri.index, y=a_sri["SRI"], name="Simulated SRI", line=dict(color=ch.WARN, width=1.4, dash="dot"))
        st.plotly_chart(ch.style(f2, "Baseline vs simulated SRI", "", 340, "SRI units"), width="stretch")
        if not a_ind.empty:
            m1, m2, m3 = st.columns(3)
            m1.metric("Level today (baseline → simulated)", f"{level} → {a_ind.iloc[-1]['risk_level']}")
            m2.metric("Channels active", f"{int(last['n_channels_active'])} → {int(a_ind.iloc[-1]['n_channels_active'])}")
            base_days = int((ind.loc[lo:hi, "n_channels_active"] >= 2).sum())
            sim_days = int((a_ind.loc[lo:hi, "n_channels_active"] >= 2).sum())
            m3.metric("Days with ≥2 channels (window)", f"{base_days} → {sim_days}")
        st.caption(f"Simulated settings: {sim['alt']}. Simulation results are model output under hypothetical parameters, "
                   "not forecasts or recommendations.")
        if st.button("Clear simulation", key="exec_sim_clear"):
            st.session_state.pop("pa_exec_sim", None)
            st.rerun()

# ---------------- latest observation timestamps
st.subheader("Latest data observations")
meta = pd.DataFrame([m.to_dict() for m in b["dataset"].metas])
if len(meta):
    st.dataframe(meta[["identifier", "name", "source", "status", "last_obs", "retrieved_at"]], width="stretch", hide_index=True)

page_assistant("exec", b)
profile_footer()
