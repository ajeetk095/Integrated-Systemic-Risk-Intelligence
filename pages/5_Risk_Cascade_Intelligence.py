import streamlit as st

from src.analytics.cascade_analysis import CASCADE_ORDER, event_sequence, hypothesis_check, zscores
from src.services import model_service as ms
from src.utils.config import STRESS_WINDOWS
from src.visualization import charts as ch
from src.visualization.page_assistant import page_assistant
from src.visualization.dashboards import date_window_slider, load_core, page_setup, show_data, sidebar, status_banner
from src.visualization.profile import profile_footer
from src.visualization.risk_network import cascade_network, sequence_timeline

page_setup("Risk Cascade Intelligence", "🕸️")
sel = sidebar()
st.title("Risk Cascade Intelligence")
st.markdown("Hypothesis under test: **volatility shock → correlation spike → funding stress → credit deterioration → systemic "
            "risk escalation**, with possible feedback loops. Three lenses below. Labels: *observed* = data, *estimated* = model "
            "output, *interpretation* = text. Precedence in time is **not** proof of causality.")
b = load_core(sel)
if b is None:
    st.stop()
status_banner(b)

max_lag = st.slider("Maximum Granger lag (trading days)", 1, 20, 5)
with st.spinner("Running pairwise Granger tests and lead-lag analysis…"):
    cas = ms.cascade_results(*sel.args, max_lag=max_lag)
panel = cas["panel"]

t1, t2, t3, t4 = st.tabs(["Transmission network", "Event sequence in a crisis", "Indicator heatmap", "Lead-lag table"])
with t1:
    st.plotly_chart(cascade_network(cas["granger"]), width="stretch")
    g = cas["granger"].copy()
    st.markdown("**Estimated: pairwise Granger tests on daily changes** (p-values Bonferroni-adjusted across lags searched)")
    st.dataframe(g.drop(columns=[c for c in ["error"] if c in g]).style.format({"F_stat": "{:.2f}", "p_value": "{:.2e}"}),
                 width="stretch", hide_index=True)
    chain = [(CASCADE_ORDER[i], CASCADE_ORDER[i + 1]) for i in range(len(CASCADE_ORDER) - 1)]
    gi = g.set_index(["from", "to"])
    st.markdown("**Hypothesised chain links**")
    for a, c in chain:
        if (a, c) in gi.index:
            r = gi.loc[(a, c)]
            st.markdown(f"- {a} → {c}: {'✅ significant' if r['significant'] else '❌ not significant'} "
                        f"(p = {r['p_value']:.2g}, lag {r['best_lag']}){' · feedback in both directions' if r.get('feedback_loop') else ''}")
    st.caption("Caveat: rolling-window indicators (21-day volatility, 60-day correlation) overlap mechanically, which inflates "
               "apparent precedence. Changes in daily spreads are noisy.")

with t2:
    names = [k for k in STRESS_WINDOWS if k in b["windows"]]
    if not names:
        st.info("No crisis inside the selected period.")
    else:
        name = st.selectbox("Crisis", names)
        c = st.columns(2)
        pre = c[0].slider("Days before window", 20, 250, 90, 10, key="cas_pre")
        z = c[1].slider("z-score threshold", 0.5, 3.0, 1.5, 0.25)
        s, e = STRESS_WINDOWS[name]
        seq = event_sequence(panel, s, e, pre, z)
        st.plotly_chart(sequence_timeline(seq, s), width="stretch")
        st.dataframe(seq, width="stretch", hide_index=True)
        st.info("**Observed:** " + hypothesis_check(seq))

with t3:
    lo, hi = date_window_slider(panel.index, "cas_win", default_years=3)
    zz = zscores(panel).loc[lo:hi].dropna()
    step = max(1, len(zz) // 250)
    zs = zz.iloc[::step]
    import plotly.graph_objects as go

    fig = go.Figure(go.Heatmap(z=zs.T.values, x=zs.index, y=list(zs.columns), zmin=-3, zmax=3,
                               colorscale=[[0, "#2563EB"], [0.5, "#111827"], [1, "#F2545B"]], colorbar=dict(title="z")))
    st.plotly_chart(ch.style(fig, "Stress heatmap: trailing 252-day z-scores", f"{lo.date()} → {hi.date()} · red = stressed", 360),
                    width="stretch")
    st.plotly_chart(ch.lines(zz, "Indicator z-scores over time", "z-score"), width="stretch")
    show_data(panel.loc[lo:hi], key="cascade_panel")

with t4:
    ll = cas["lead_lag"]
    st.markdown("**Observed: lead-lag cross-correlation of daily changes.** best_lag > 0 means *from* moves before *to*.")
    st.dataframe(ll.style.format({"corr_at_best_lag": "{:.3f}", "contemporaneous_corr": "{:.3f}"}),
                 width="stretch", hide_index=True)

page_assistant("cascade", b)
profile_footer()
