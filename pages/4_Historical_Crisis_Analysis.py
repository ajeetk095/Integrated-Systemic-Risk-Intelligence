import pandas as pd
import streamlit as st
from plotly.subplots import make_subplots

from src.analytics.crisis_analysis import comparison_table, crisis_summary, crisis_window
from src.analytics.early_warning import extended_evaluation, lead_time_and_false_positive_analysis
from src.utils.config import CRISIS_NOTES, STRESS_WINDOWS
from src.visualization import charts as ch
from src.visualization.page_assistant import page_assistant
from src.visualization.dashboards import fmt, load_core, page_setup, show_data, sidebar, status_banner
from src.visualization.profile import profile_footer

page_setup("Historical Crisis Analysis", "🏛️")
sel = sidebar()
st.title("Historical Crisis Analysis")
b = load_core(sel)
if b is None:
    st.stop()
status_banner(b)
df, A, sig, sri = b["dataset"].df, list(sel.tickers), b["signals"], b["sri"]
p = b["params"]

with st.expander("Evaluation design (defined before comparing models)", expanded=False):
    st.markdown(f"""
- **Event label:** first trading day of each stress window (dates below, from the notebook).
- **Prediction window:** the {p.lead_lookback} trading days before the event (identical for every model).
- **Lead time:** trading days between the *first* flag in the prediction window and the event (notebook definition).
- **False-positive rate:** share of flag days whose forward {p.drawdown_lookahead}-day cumulative market return is above
  {p.drawdown_threshold:.0%} (notebook definition), plus episode-based metrics.
- **Point-in-time:** all thresholds use trailing windows; in corrected mode the VaR and SRI thresholds are lagged one day and
  channel 2 uses only past credit data.
- **Benchmark:** 250-day historical 99% VaR breach of the equal-weighted portfolio.
""")

available = [k for k in STRESS_WINDOWS if k in b["windows"]]
if not available:
    st.warning("None of the three crisis windows falls inside the selected date range. Extend the start date to 2006 or earlier.")
    st.stop()

# ---------------- overview
st.subheader("Integrated vs traditional: all crises")
st.plotly_chart(ch.lead_time_chart(b["evaluation"], b["lead_table"]), width="stretch")
c = st.columns([1, 1.4])
c[0].markdown("**Lead times (trading days, notebook definition)**")
c[0].dataframe(b["lead_table"], width="stretch")
c[0].markdown("**False-positive rate**")
c[0].dataframe(b["fpr"].to_frame(), width="stretch")
c[1].markdown("**Extended evaluation — every channel on the same design**")
ev = b["evaluation"]
c[1].dataframe(ev[["hits", "missed", "true_positive_rate", "mean_lead_days", "flag_rate", "fpr_notebook_def",
                   "share_false_episodes", "mean_episode_length_days", "switches_per_year"]].style.format(precision=3),
               width="stretch")
st.caption("With three events, hit rates and lead times are descriptive only — they carry no statistical significance. "
           "An isolated early flag counts as a 'lead'; check signal persistence (episode length, pre-window flag share).")

with st.expander("Sensitivity of the comparison to the evaluation settings"):
    cc = st.columns(3)
    lb = cc[0].slider("Pre-window (trading days)", 20, 120, p.lead_lookback, 10)
    dd = cc[1].slider("Drawdown threshold", -0.15, -0.01, p.drawdown_threshold, 0.01)
    la = cc[2].slider("Forward horizon (days)", 5, 60, p.drawdown_lookahead, 5)
    lt2, fpr2 = lead_time_and_false_positive_analysis(sig, b["windows"], dd, la, lb)
    ev2 = extended_evaluation(sig, b["windows"], lb, dd, la)
    st.dataframe(lt2, width="stretch")
    st.write("False-positive rate:", {k: round(v, 3) for k, v in fpr2.items()})
    st.dataframe(ev2.loc[["integrated_flag", "traditional_VaR_flag"], ["hits", "mean_lead_days", "fpr_notebook_def",
                                                                          "share_false_episodes"]], width="stretch")

# ---------------- per-crisis
st.subheader("Crisis deep-dive")
name = st.radio("Select event", available, horizontal=True)
s0, e0 = STRESS_WINDOWS[name]
st.info(CRISIS_NOTES[name] + f"  \n**Stress window (notebook definition):** {s0} → {e0}")
cc = st.columns(2)
pre = cc[0].slider("Days shown before window", 20, 250, 90, 10)
post = cc[1].slider("Days shown after window", 10, 250, 60, 10)
w0, w1 = crisis_window(s0, e0, pre, post)
summ = crisis_summary(df, A, sig, sri, name, p.lead_lookback)
cov = summ["coverage"]
if not cov["covered"]:
    st.warning("Insufficient data coverage for this window in the selected dataset.")
m = st.columns(5)
m[0].metric("Integrated lead", "no flag" if summ["lead_days"]["integrated_flag"] is None else f"{summ['lead_days']['integrated_flag']} d")
m[1].metric("VaR lead", "no flag" if summ["lead_days"]["traditional_VaR_flag"] is None else f"{summ['lead_days']['traditional_VaR_flag']} d")
m[2].metric("Max cum. drawdown in window", fmt(summ["max_cum_drawdown_in_window"], "{:.1%}"))
m[3].metric("Vol pre → in", f"{fmt(summ['realized_vol_pre_ann'], '{:.0%}')} → {fmt(summ['realized_vol_in_ann'], '{:.0%}')}")
m[4].metric("Avg corr pre → in", f"{fmt(summ['avg_corr_pre'], '{:.2f}')} → {fmt(summ['avg_corr_in'], '{:.2f}')}")

sub = sig.loc[w0:w1]
fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.3, 0.25, 0.25, 0.2],
                    subplot_titles=["Cumulative equal-weight return", "SRI and threshold", "Credit & funding spreads (%)",
                                    "Signals (1 = flag)"])
fig.add_scatter(x=sub.index, y=sub["mkt_return"].cumsum(), name="Cum. log return", line=dict(color=ch.ACCENT), row=1, col=1)
s = sri.loc[w0:w1]
fig.add_scatter(x=s.index, y=s["SRI"], name="SRI", line=dict(color=ch.ACCENT2), row=2, col=1)
fig.add_scatter(x=s.index, y=s["SRI_threshold"], name="SRI threshold", line=dict(color=ch.WARN, dash="dot"), row=2, col=1)
fig.add_scatter(x=s.index, y=df["credit_spread"].loc[w0:w1], name="Credit spread", line=dict(color=ch.VIOLET), row=3, col=1)
fig.add_scatter(x=s.index, y=df["funding_spread"].loc[w0:w1], name="Funding spread", line=dict(color=ch.BAD), row=3, col=1)
for i, (col, lab, colr) in enumerate([("integrated_flag", "Integrated", ch.GOOD), ("traditional_VaR_flag", "VaR breach", ch.WARN),
                                      ("channel_1_correlation_credit_SRI", "Ch1", "#6B7280"),
                                      ("channel_2_credit_loss_x_correlation", "Ch2", "#6B7280"),
                                      ("channel_3_funding_stress_regime", "Ch3", "#6B7280")]):
    f = sub[sub[col]]
    fig.add_scatter(x=f.index, y=[5 - i] * len(f), mode="markers", marker=dict(symbol="line-ns-open", size=9, color=colr),
                    name=lab, row=4, col=1)
for r in range(1, 5):
    fig.add_vrect(x0=s0, x1=e0, fillcolor="rgba(242,84,91,0.13)", line_width=0, row=r, col=1)
fig.update_yaxes(tickvals=[5, 4, 3, 2, 1], ticktext=["Integrated", "VaR", "Ch1", "Ch2", "Ch3"], row=4, col=1)
fig.update_annotations(font=dict(size=11, color=ch.MUTED))
st.plotly_chart(ch.style(fig, f"{name}: signal timeline", f"{w0.date()} → {w1.date()} · shaded = stress window", 820),
                width="stretch")

st.markdown("**First warning dates in the pre-window**")
st.dataframe(pd.DataFrame({"first_flag": summ["first_flag_dates"], "lead_days": summ["lead_days"]}), width="stretch")
show_data(sub, key=f"crisis_{name}")

st.subheader("Crisis comparison")
all_s = [crisis_summary(df, A, sig, sri, n, p.lead_lookback) for n in available]
st.dataframe(comparison_table(all_s), width="stretch")
st.session_state["crisis_summaries"] = all_s

page_assistant("crisis", b)
profile_footer()
