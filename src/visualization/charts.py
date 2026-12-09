"""
Plotly chart builders with one consistent institutional theme.
Every chart: title, axis labels with units, legend, date range in subtitle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..utils.config import RISK_COLORS, STRESS_WINDOWS

BG, PANEL, GRID, TEXT, MUTED = "#0B0F17", "#111827", "#1F2937", "#E5E7EB", "#9CA3AF"
ACCENT, ACCENT2, WARN, BAD, GOOD, VIOLET = "#4FA3FF", "#22D3EE", "#F5B841", "#F2545B", "#34D399", "#A78BFA"
SERIES = [ACCENT, WARN, ACCENT2, VIOLET, GOOD, BAD, "#F472B6", "#FB923C", "#94A3B8", "#FACC15"]


def _range(idx) -> str:
    try:
        return f"{pd.Timestamp(idx.min()).date()} → {pd.Timestamp(idx.max()).date()}"
    except Exception:
        return ""


def style(fig: go.Figure, title: str, subtitle: str = "", height: int = 420, y_title: str = "", x_title: str = "") -> go.Figure:
    t = f"<b>{title}</b>" + (f"<br><span style='font-size:12px;color:{MUTED}'>{subtitle}</span>" if subtitle else "")
    fig.update_layout(
        title=dict(text=t, x=0.01, xanchor="left", font=dict(size=15, color=TEXT)),
        paper_bgcolor=PANEL, plot_bgcolor=PANEL, height=height, font=dict(family="IBM Plex Sans, sans-serif", color=TEXT, size=12),
        margin=dict(l=55, r=20, t=70 if subtitle else 50, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        hovermode="x unified", colorway=SERIES,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, title_text=x_title, showspikes=True, spikecolor=MUTED, spikethickness=1)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, title_text=y_title)
    return fig


def shade_crises(fig: go.Figure, idx, row=None, col=None) -> None:
    lo, hi = pd.Timestamp(idx.min()), pd.Timestamp(idx.max())
    shown = 0
    for name, (s, e) in STRESS_WINDOWS.items():
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        if e < lo or s > hi:
            continue
        kw = dict(x0=max(s, lo), x1=min(e, hi), fillcolor="rgba(242,84,91,0.13)", line_width=0, layer="below")
        if row:
            fig.add_vrect(row=row, col=col, **kw)
        else:
            # alternate label height + side so neighbouring windows (Aug 2007 / 2008 GFC) never print on top of each other
            fig.add_vrect(annotation_text=name, annotation_position="top left" if shown % 2 == 0 else "top right",
                          annotation_yshift=-(shown % 2) * 16, annotation_font=dict(size=10, color=MUTED), **kw)
        shown += 1


def sri_chart(sri: pd.DataFrame, title="Systemic Risk Indicator (SRI)", show_flags=True, show_shading=True,
              range_slider=True) -> go.Figure:
    d = sri.dropna(subset=["SRI"])
    fig = go.Figure()
    fig.add_scatter(x=d.index, y=d["SRI"], name="SRI", line=dict(color=ACCENT, width=1.4))
    fig.add_scatter(x=d.index, y=d["SRI_threshold"], name="Threshold (rolling 90th pct)", line=dict(color=WARN, width=1.2, dash="dot"))
    if show_flags:
        f = d[d["SRI_flag"]]
        fig.add_scatter(x=f.index, y=f["SRI"], mode="markers", name="Flag (SRI > threshold)",
                        marker=dict(color=BAD, size=5, line=dict(width=0.5, color=PANEL)),
                        hovertemplate="%{x|%Y-%m-%d}<br>SRI %{y:.2f}<extra>flag</extra>")
    if show_shading:
        shade_crises(fig, d.index)
    fig = style(fig, title, f"z(AR) × (1 + max(z(credit widening), 0)) · {_range(d.index)}"
                + (" · shaded = stress windows" if show_shading else ""), y_title="SRI (z-score units)")
    if range_slider:
        fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.07, bgcolor=BG))
        fig.update_layout(height=470)
    return fig


def lines(df: pd.DataFrame, title: str, y_title: str, subtitle: str = "", height=380, crises=True) -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(df.columns):
        fig.add_scatter(x=df.index, y=df[c], name=str(c), line=dict(width=1.3, color=SERIES[i % len(SERIES)]))
    if crises and isinstance(df.index, pd.DatetimeIndex) and len(df):
        shade_crises(fig, df.index)
    return style(fig, title, (subtitle + " · " if subtitle else "") + _range(df.index), height, y_title)


def stacked_panels(df: pd.DataFrame, title: str, units: dict, height=720) -> go.Figure:
    cols = list(df.columns)
    fig = make_subplots(rows=len(cols), cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        subplot_titles=[f"{c} ({units.get(c, '')})" for c in cols])
    for i, c in enumerate(cols, 1):
        fig.add_scatter(x=df.index, y=df[c], name=c, line=dict(width=1.2, color=SERIES[(i - 1) % len(SERIES)]), row=i, col=1)
        shade_crises(fig, df.index, row=i, col=1)
    fig.update_annotations(font=dict(size=11, color=MUTED))
    fig = style(fig, title, _range(df.index), height)
    fig.update_layout(showlegend=False)
    return fig


def heatmap(m: pd.DataFrame, title: str, subtitle: str = "", zmin=-1, zmax=1, height=430, fmt=".2f") -> go.Figure:
    fig = go.Figure(go.Heatmap(z=m.values, x=list(m.columns), y=list(m.index), zmin=zmin, zmax=zmax,
                               colorscale=[[0, "#2563EB"], [0.5, "#111827"], [1, "#F2545B"]],
                               text=np.round(m.values, 2), texttemplate="%{text:" + fmt + "}", textfont=dict(size=10),
                               colorbar=dict(title="ρ", thickness=12)))
    fig = style(fig, title, subtitle, height)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    return fig


def risk_timeline(ind: pd.DataFrame, title="Risk classification timeline", resolution: str = "Auto") -> go.Figure:
    d = ind.dropna(subset=["risk_level"])
    weekly = resolution == "Weekly (max)" or (resolution == "Auto" and len(d) > 500)
    note = ""
    if weekly and len(d):
        from ..analytics.risk_metrics import classify
        n = d["n_channels_active"].resample("W-FRI").max().dropna()
        d = pd.DataFrame({"n_channels_active": n, "risk_level": classify(n)})
        note = " · weekly maximum (hover for the exact week)"
    fig = go.Figure()
    for lvl, col in RISK_COLORS.items():
        sub = d[d["risk_level"] == lvl]
        if len(sub):
            fig.add_bar(x=sub.index, y=sub["n_channels_active"].clip(lower=0.15), name=lvl, marker_color=col,
                        marker_line_width=0, customdata=sub["n_channels_active"],
                        hovertemplate="%{x|%Y-%m-%d}<br>%{customdata:.0f} channel(s) active<extra>" + lvl + "</extra>")
    shade_crises(fig, d.index)
    fig = style(fig, title, f"Channels active (0–3) mapped to Normal / Elevated / High / Critical · {_range(d.index)}{note}", 300,
                "Channels active")
    fig.update_layout(bargap=0, barmode="overlay")
    fig.update_yaxes(range=[0, 3.2], dtick=1)
    return fig


def _gauge_color(pct: float) -> str:
    return GOOD if pct < 50 else WARN if pct < 80 else "#F07B3F" if pct < 95 else BAD


def gauge(value: float, title: str, suffix="") -> go.Figure:
    """Percentile gauge. The number sits *below* the dial (no overlap with the arc, never truncated);
    a missing value is shown as n/a instead of a misleading zero."""
    from ..utils.formatting import ordinal
    missing = value is None or (isinstance(value, float) and np.isnan(value))
    v = 0.0 if missing else float(value) * 100
    fig = go.Figure(go.Indicator(
        mode="gauge", value=v,
        gauge=dict(axis=dict(range=[0, 100], tickvals=[0, 50, 80, 95, 100], ticktext=["0", "50", "80", "95", "100"],
                             tickfont=dict(size=10, color=MUTED), tickcolor=MUTED),
                   bar=dict(color=MUTED if missing else _gauge_color(v), thickness=0.28), bgcolor=GRID, borderwidth=0,
                   steps=[dict(range=[0, 50], color="#14301F"), dict(range=[50, 80], color="#3A3214"),
                          dict(range=[80, 95], color="#40261A"), dict(range=[95, 100], color="#46191C")]),
        domain=dict(x=[0.04, 0.96], y=[0.30, 1.0])))
    fig.add_annotation(x=0.5, y=0.16, xref="paper", yref="paper", showarrow=False,
                       text=f"<b>{'n/a' if missing else ordinal(v)}</b>", font=dict(size=24, color=TEXT))
    fig.add_annotation(x=0.5, y=-0.02, xref="paper", yref="paper", showarrow=False, yanchor="bottom",
                       text="percentile vs history", font=dict(size=11, color=MUTED))
    fig.update_layout(paper_bgcolor=PANEL, height=210, margin=dict(l=14, r=14, t=34, b=8),
                      title=dict(text=title, font=dict(size=13, color=MUTED), x=0.04), font=dict(color=TEXT))
    return fig


def bar(series: pd.Series, title: str, y_title: str, subtitle="", color=ACCENT, height=360) -> go.Figure:
    fig = go.Figure(go.Bar(x=[str(i) for i in series.index], y=series.values, marker_color=color,
                           text=[f"{v:.3g}" for v in series.values], textposition="outside"))
    fig = style(fig, title, subtitle, height, y_title)
    fig.update_layout(hovermode="closest")
    return fig


def ci_chart(table: pd.DataFrame, title: str, subtitle="", y_title="Average pairwise correlation") -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=list(table.index), y=table["observed"], mode="markers", marker=dict(size=11, color=ACCENT),
                    error_y=dict(type="data", symmetric=False, array=table["ci_high"] - table["observed"],
                                 arrayminus=table["observed"] - table["ci_low"], color=WARN, thickness=1.6, width=8),
                    name="Observed ± 95% block-bootstrap CI")
    fig = style(fig, title, subtitle, 380, y_title)
    fig.update_layout(hovermode="closest")
    return fig


def band_chart(band: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=band.index, y=band["ci_high"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=band.index, y=band["ci_low"], fill="tonexty", fillcolor="rgba(79,163,255,0.22)", line=dict(width=0),
                    name="95% CI")
    fig.add_scatter(x=band.index, y=band["observed"], name="Observed", line=dict(color=ACCENT, width=1.4))
    shade_crises(fig, band.index)
    return style(fig, title, f"60-day windows, block bootstrap (block 5, 200 reps) · {_range(band.index)}", 380,
                 "Average pairwise correlation")


def lead_time_chart(ev: pd.DataFrame, lead: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Lead time by crisis (trading days)", "False-positive rate & flag rate"])
    cols = [c for c in lead.columns]
    for i, c in enumerate(cols):
        fig.add_bar(x=list(lead.index), y=lead[c], name=c.replace("_lead_days", "").replace("_", " "),
                    marker_color=[ACCENT, WARN][i % 2], row=1, col=1)
    sel = [s for s in ["integrated_flag", "traditional_VaR_flag"] if s in ev.index]
    fig.add_bar(x=[s.replace("_flag", "") for s in sel], y=ev.loc[sel, "fpr_notebook_def"], name="False-positive rate",
                marker_color=BAD, row=1, col=2)
    fig.add_bar(x=[s.replace("_flag", "") for s in sel], y=ev.loc[sel, "flag_rate"], name="Flag rate",
                marker_color=VIOLET, row=1, col=2)
    fig.update_annotations(font=dict(size=12, color=MUTED))
    fig = style(fig, "Early-warning comparison: integrated vs traditional VaR", "Missing bar = no flag in the 60-day pre-window", 400)
    fig.update_layout(hovermode="closest", barmode="group")
    return fig


def scatter_actual_pred(preds: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=preds.index, y=preds["actual"], mode="lines", name="Actual 10-day credit loss", line=dict(color=MUTED, width=0.8))
    for i, c in enumerate([c for c in preds.columns if c.startswith("q")]):
        fig.add_scatter(x=preds.index, y=preds[c], name=f"Predicted {c[1:]}th pct", line=dict(width=1.2, color=[ACCENT, WARN, BAD][i % 3]))
    shade_crises(fig, preds.index)
    return style(fig, "Quantile regression: predicted tail quantiles vs actual credit loss",
                 f"Forward 10-day change in quality spread · {_range(preds.index)}", 420, "Percentage points")
