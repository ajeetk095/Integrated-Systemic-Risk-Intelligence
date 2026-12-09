import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics.risk_metrics import ESCALATION, key_developments
from src.utils.config import RISK_COLORS
from src.visualization import charts as ch
from src.visualization.dashboards import card, date_window_slider, fmt, load_core, page_setup, risk_pill, show_data, sidebar, status_banner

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
                   f"threshold {fmt(sri_row['SRI_threshold'], '{:.2f}')} · {fmt(last['SRI_pct']*100, '{:.0f}')}th pct"),
              unsafe_allow_html=True)
c[1].markdown(card("Channels active", f"{int(last['n_channels_active'])} / 3", "≥2 = integrated warning",
                   RISK_COLORS.get(level)), unsafe_allow_html=True)
c[2].markdown(card("Credit stress", fmt(last["credit_spread"], "{:.2f}%"), f"{fmt(last['credit_pct']*100, '{:.0f}')}th pct (credit spread)"),
              unsafe_allow_html=True)
c[3].markdown(card("Funding stress", fmt(last["funding_composite_z"], "{:+.2f} z"), f"spread at {fmt(last['funding_pct']*100, '{:.0f}')}th pct"),
              unsafe_allow_html=True)
c[4].markdown(card("Market volatility", fmt(last["volatility_ann"], "{:.1%}"), f"21d ann. · {fmt(last['volatility_pct']*100, '{:.0f}')}th pct"),
              unsafe_allow_html=True)
c[5].markdown(card("Correlation stress", fmt(last["avg_corr"], "{:.2f}"), f"60d avg pairwise · {fmt(last['correlation_pct']*100, '{:.0f}')}th pct"),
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
    col.plotly_chart(ch.gauge(last[k], lab), use_container_width=True, config={"displayModeBar": False})

# ---------------- history
st.subheader("Historical risk trend")
lo, hi = date_window_slider(ind.index, "exec_win", default_years=50)
st.plotly_chart(ch.sri_chart(b["sri"].loc[lo:hi]), use_container_width=True)
st.plotly_chart(ch.risk_timeline(ind.loc[lo:hi]), use_container_width=True)

contrib = b["sri"].loc[lo:hi, ["contrib_correlation", "contrib_credit_amplification"]].dropna()
fig = go.Figure()
fig.add_scatter(x=contrib.index, y=contrib["contrib_correlation"], name="Correlation term z(AR)", stackgroup="one",
                line=dict(width=0.5, color=ch.ACCENT))
fig.add_scatter(x=contrib.index, y=contrib["contrib_credit_amplification"], name="Credit amplification z(AR)·cw⁺",
                stackgroup="one", line=dict(width=0.5, color=ch.WARN))
st.plotly_chart(ch.style(fig, "SRI attribution: correlation vs credit amplification",
                         "Exact additive split of SRI = z(AR) + z(AR)·max(z(cw),0)", 340, "SRI units"), use_container_width=True)
show_data(ind.loc[lo:hi], key="executive_indicators")

# ---------------- latest observation timestamps
st.subheader("Latest data observations")
meta = pd.DataFrame([m.to_dict() for m in b["dataset"].metas])
if len(meta):
    st.dataframe(meta[["identifier", "name", "source", "status", "last_obs", "retrieved_at"]], use_container_width=True, hide_index=True)
