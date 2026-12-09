"""Risk-cascade network: nodes = risk domains, edges = significant Granger precedence (not causality)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .charts import ACCENT, BAD, MUTED, PANEL, TEXT, WARN, style

POS = {"Volatility": (0.0, 1.0), "Correlation": (0.95, 0.31), "Funding": (0.59, -0.81),
       "Credit": (-0.59, -0.81), "Systemic risk": (-0.95, 0.31)}


def cascade_network(granger: pd.DataFrame, alpha_label="Bonferroni-adjusted 5%") -> go.Figure:
    fig = go.Figure()
    g = granger[granger["significant"]] if len(granger) else granger
    max_f = max(float(g["F_stat"].max()), 1.0) if len(g) else 1.0
    for _, r in g.iterrows():
        (x0, y0), (x1, y1) = POS[r["from"]], POS[r["to"]]
        # offset bidirectional edges so both are visible
        dx, dy = y1 - y0, x0 - x1
        nrm = np.hypot(dx, dy) or 1
        ox, oy = 0.05 * dx / nrm, 0.05 * dy / nrm
        w = 1 + 5 * np.sqrt(r["F_stat"] / max_f)
        col = BAD if r.get("feedback_loop") else WARN
        fig.add_annotation(x=x1 * 0.82 + x0 * 0.18 + ox, y=y1 * 0.82 + y0 * 0.18 + oy, ax=x0 * 0.82 + x1 * 0.18 + ox,
                           ay=y0 * 0.82 + y1 * 0.18 + oy, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                           arrowhead=3, arrowsize=1, arrowwidth=w, arrowcolor=col, opacity=0.8,
                           hovertext=f"{r['from']} → {r['to']}: F={r['F_stat']:.1f}, p={r['p_value']:.2g}, lag {r['best_lag']}")
    xs, ys = zip(*POS.values())
    fig.add_scatter(x=xs, y=ys, mode="markers+text", text=list(POS), textposition="middle center",
                    marker=dict(size=78, color="#0F2742", line=dict(color=ACCENT, width=2)),
                    textfont=dict(color=TEXT, size=12), hoverinfo="text", showlegend=False)
    fig = style(fig, "Risk-transmission network (Granger precedence)",
                f"Arrow = X helps predict Y ({alpha_label}); width ∝ √F; red = two-way (feedback). Precedence ≠ causality.", 520)
    fig.update_xaxes(visible=False, range=[-1.35, 1.35])
    fig.update_yaxes(visible=False, range=[-1.2, 1.3], scaleanchor="x")
    fig.update_layout(hovermode="closest", plot_bgcolor=PANEL)
    return fig


def sequence_timeline(seq: pd.DataFrame, crisis_start) -> go.Figure:
    d = seq.dropna(subset=["first_cross"])
    fig = go.Figure()
    fig.add_scatter(x=d["first_cross"], y=d["indicator"], mode="markers+text", marker=dict(size=14, color=ACCENT),
                    text=[f"#{int(o)}" for o in d["order"]], textposition="middle right", name="First z > threshold")
    fig.add_scatter(x=d["peak_date"], y=d["indicator"], mode="markers", marker=dict(size=10, color=BAD, symbol="diamond"),
                    name="Peak z")
    fig.add_vline(x=pd.Timestamp(crisis_start), line=dict(color=MUTED, dash="dash"))
    fig.add_annotation(x=pd.Timestamp(crisis_start), y=1.05, yref="paper", text="Stress window start", showarrow=False,
                       font=dict(color=MUTED, size=10))
    fig = style(fig, "Observed sequence of stress signals", "First crossing of the trailing z-score threshold per indicator",
                360, x_title="Date")
    fig.update_layout(hovermode="closest")
    return fig
