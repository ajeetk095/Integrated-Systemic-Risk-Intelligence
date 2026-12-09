"""
Shared Streamlit UI: theme CSS, global sidebar controls (shared across pages
via session_state), data-status banners, metric cards, and the loader that
turns a selection into computed results with graceful error handling.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import html

import pandas as pd
import streamlit as st

from ..data.providers import DataStatus
from ..services import model_service as ms
from ..services.refresh_service import refresh_all
from ..utils.config import (APP_NAME, APP_SHORT, APP_TAGLINE, ASSET_GROUPS, DEFAULT_PARAMS, DISCLAIMER, FUNDING_CHOICES,
                            NOTEBOOK_END, NOTEBOOK_START, PARAM_SPECS, RISK_COLORS)
from ..utils.validation import ValidationError, validate_date_range

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, .stText { font-family: 'IBM Plex Sans', sans-serif; }
code, .mono { font-family: 'IBM Plex Mono', monospace !important; }
.block-container { padding-top: 2.2rem; max-width: 1400px; }
h1, h2, h3 { letter-spacing: -0.01em; }
.sri-card { background:#111827; border:1px solid #1F2937; border-radius:10px; padding:14px 16px; height:100%; min-height:118px; }
.sri-card .lbl { color:#9CA3AF; font-size:0.78rem; text-transform:uppercase; letter-spacing:0.06em; }
.sri-card .val { color:#E5E7EB; font-size:1.55rem; font-weight:600; font-family:'IBM Plex Mono', monospace; margin-top:2px; }
.sri-card .sub { color:#9CA3AF; font-size:0.8rem; margin-top:2px; }
.pill { display:inline-block; padding:3px 10px; border-radius:999px; font-size:0.78rem; font-weight:600; }
.banner { border-radius:8px; padding:10px 14px; margin:4px 0 14px 0; font-size:0.88rem; border:1px solid; }
.banner.sim { background:rgba(245,184,65,0.10); border-color:#F5B841; color:#F5D48A; }
.banner.live { background:rgba(52,211,153,0.08); border-color:#2F8F6B; color:#A7F3D0; }
.banner.hist { background:rgba(79,163,255,0.08); border-color:#2B6CB0; color:#BFDBFE; }
.banner.warn { background:rgba(242,84,91,0.10); border-color:#F2545B; color:#FCA5A5; }
.brand { font-weight:700; font-size:1.05rem; color:#E5E7EB; }
.brand span { color:#4FA3FF; }
.small-muted { color:#9CA3AF; font-size:0.82rem; }
div[data-testid="stMetricValue"] { font-family:'IBM Plex Mono', monospace; }
</style>
"""


@dataclass(frozen=True)
class Selection:
    mode: str
    tickers: tuple
    start: str
    end: str
    funding: str
    faithful: bool
    overrides: tuple = ()   # ((param_name, value), ...) — only values that differ from the defaults

    @property
    def variant(self):
        """What the model service receives as its 6th argument: a plain bool, or (faithful, overrides)."""
        return (self.faithful, self.overrides) if self.overrides else self.faithful

    @property
    def args(self):
        return (self.mode, self.tickers, self.start, self.end, self.funding, self.variant)

    @property
    def data_args(self):
        return (self.mode, self.tickers, self.start, self.end, self.funding)


def page_setup(title: str, icon: str = "📡") -> None:
    st.set_page_config(page_title=f"{title} · {APP_SHORT}", page_icon=icon, layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)


def clear_results() -> None:
    """Drop cached model output and per-page transient state (chats, saved summaries), keep the user's selections."""
    try:
        st.cache_data.clear()
    except Exception:  # noqa: BLE001
        pass
    ms.clear_memory_caches()
    for k in list(st.session_state.keys()):
        if k.startswith(("pa_", "chat", "crisis_summaries", "full_bundle_key", "pending_q")):
            del st.session_state[k]
    st.toast("Results, chats and saved outputs cleared.")


def reset_all() -> None:
    """Back to a clean first visit: all widgets and stored state return to their defaults."""
    clear_results()
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.toast("All settings reset to defaults.")


def _defaults():
    ss = st.session_state
    ss.setdefault("sel_mode", ms.MODE_REAL)
    ss.setdefault("sel_group", list(ASSET_GROUPS)[0])
    ss.setdefault("sel_start", date(2006, 1, 1))
    ss.setdefault("sel_end", date.today())
    ss.setdefault("sel_funding", list(FUNDING_CHOICES)[0])
    ss.setdefault("sel_faithful", False)


def sidebar() -> Selection:
    _defaults()
    ss = st.session_state
    with st.sidebar:
        st.markdown(f"<div class='brand'>{APP_SHORT} <span>·</span> {APP_NAME}</div>"
                    f"<div class='small-muted'>{APP_TAGLINE}</div>", unsafe_allow_html=True)
        st.divider()
        mode = st.radio("Data source", [ms.MODE_REAL, ms.MODE_SIM], key="sel_mode",
                        help="Live = Yahoo Finance + FRED downloads. Simulated = the notebook's synthetic dataset, used only to "
                             "reproduce the submitted results.")
        if mode == ms.MODE_SIM:
            lo, hi = date.fromisoformat(NOTEBOOK_START), date.fromisoformat(NOTEBOOK_END)
            if not (lo <= ss.sel_start <= hi):
                ss.sel_start = lo
            if not (lo <= ss.sel_end <= hi):
                ss.sel_end = hi
        else:
            lo, hi = date(1999, 1, 1), date.today()
            if ss.sel_end > hi:
                ss.sel_end = hi
        c1, c2 = st.columns(2)
        start = c1.date_input("Start", key="sel_start", min_value=lo, max_value=hi)
        end = c2.date_input("End", key="sel_end", min_value=lo, max_value=hi)
        group = st.selectbox("Asset group", list(ASSET_GROUPS), key="sel_group")
        funding_label = st.selectbox("Funding-stress series", list(FUNDING_CHOICES), key="sel_funding",
                                     disabled=mode == ms.MODE_SIM,
                                     help="TEDRATE ends Jan 2022; CP − T-bill covers 1997 to today.")
        faithful = st.toggle("Notebook-faithful mode", key="sel_faithful",
                             help="ON reproduces the notebook exactly, including its look-ahead issues (AUDIT F1–F3). "
                                  "OFF applies the documented corrections (recommended).")
        overrides = []
        with st.expander("⚙ Model parameters", expanded=False):
            st.caption("Change a parameter and every page recomputes with it. Values equal to the defaults are not overrides.")
            for name, (label, lo_, hi_, step, help_) in PARAM_SPECS.items():
                default = getattr(DEFAULT_PARAMS, name)
                is_int = isinstance(default, int)
                v = st.slider(label, min_value=int(lo_) if is_int else float(lo_), max_value=int(hi_) if is_int else float(hi_),
                              value=default, step=int(step) if is_int else float(step), key=f"par_{name}", help=help_)
                if v != default:
                    overrides.append((name, v))
            if overrides:
                st.info(f"{len(overrides)} parameter(s) differ from the defaults.")
        b1, b2 = st.columns(2)
        if b1.button("↻ Refresh", width="stretch", help="Clears cached downloads and model results, then recomputes."):
            n = refresh_all()
            st.toast(f"Caches cleared ({n} cached files). Reloading…")
            st.rerun()
        b2.button("🧹 Clear", width="stretch", on_click=clear_results,
                  help="Clears computed results, chat histories and saved page outputs (keeps your selections).")
        st.button("↺ Reset all settings", width="stretch", on_click=reset_all,
                  help="Restores every selection, parameter, display window and chat to the defaults.")
        st.divider()
        st.caption(DISCLAIMER)
    return Selection(mode, tuple(ASSET_GROUPS[group]), str(start), str(end), FUNDING_CHOICES[funding_label], bool(faithful),
                     tuple(overrides))


def load_core(sel: Selection) -> dict | None:
    """Compute core results with progress feedback. Never crashes the page; never silently falls back to synthetic data."""
    try:
        validate_date_range(sel.start, sel.end, min_days=500)
    except ValidationError as exc:
        st.error(f"Invalid date range: {exc}")
        return None
    try:
        with st.spinner("Downloading data and running the integrated risk engine…"):
            return ms.core_results(*sel.args)
    except Exception as exc:  # noqa: BLE001
        st.markdown(f"<div class='banner warn'><b>Live data could not be loaded.</b> {type(exc).__name__}: "
                    f"{html.escape(str(exc)[:300])}</div>", unsafe_allow_html=True)
        st.info("No values have been substituted. You can retry with **Refresh data**, shorten the date range, choose the "
                "TED series, or explicitly switch the sidebar to **Notebook reproduction (SIMULATED data)** to explore "
                "the submitted results.")
        return None


def status_banner(bundle: dict) -> None:
    ds = bundle["dataset"]
    last = ds.df.index.max().date()
    if ds.status == DataStatus.SIMULATED:
        st.markdown("<div class='banner sim'><b>SIMULATED DATA — notebook reproduction.</b> These are the synthetic series that "
                    "produced every number in the submitted notebook and report. They are not empirical market evidence.</div>",
                    unsafe_allow_html=True)
    else:
        cls = "live" if ds.status == DataStatus.LATEST else "hist"
        st.markdown(f"<div class='banner {cls}'><b>{ds.status.value}</b> end-of-day data · last observation <b>{last}</b> · "
                    f"{ds.source_label}. Not real-time; Yahoo/FRED publish with a delay.</div>", unsafe_allow_html=True)
    if ds.errors:
        st.warning("Some optional series failed: " + "; ".join(f"{k}: {v[:120]}" for k, v in ds.errors.items()))
    if bundle["params"].faithful:
        st.caption("⚠ Notebook-faithful mode: channel 2 uses the forward-looking credit proxy (look-ahead bias) — for reproduction only.")
    if bundle.get("skipped_windows"):
        st.caption("Crisis windows outside the selected range (not evaluated): " + ", ".join(bundle["skipped_windows"]))


def card(label: str, value: str, sub: str = "", color: str | None = None) -> str:
    style = f"style='color:{color}'" if color else ""
    return (f"<div class='sri-card'><div class='lbl'>{label}</div><div class='val' {style}>{value}</div>"
            f"<div class='sub'>{sub}</div></div>")


def risk_pill(level: str) -> str:
    c = RISK_COLORS.get(level, "#8A94A6")
    return f"<span class='pill' style='background:{c}22;color:{c};border:1px solid {c}'>{level}</span>"


def show_data(df: pd.DataFrame, label: str = "Inspect underlying data", key: str | None = None) -> None:
    with st.expander(label):
        st.dataframe(df, width="stretch", height=280)
        st.download_button("Download CSV", df.to_csv().encode(), file_name=f"{(key or 'data')}.csv", mime="text/csv",
                           key=f"dl_{key or label}")


def fmt(x, f="{:.3f}", na="—"):
    try:
        if x is None or pd.isna(x):
            return na
        return f.format(x)
    except (TypeError, ValueError):
        return na


QUICK_RANGES = {"1M": 30, "3M": 91, "6M": 182, "1Y": 365, "3Y": 3 * 365, "5Y": 5 * 365, "All": None}


def date_window_slider(idx: pd.DatetimeIndex, key: str, default_years: int = 3) -> tuple[pd.Timestamp, pd.Timestamp]:
    lo, hi = idx.min().date(), idx.max().date()
    ss = st.session_state
    default_label = {1: "1Y", 3: "3Y", 5: "5Y"}.get(default_years, "All" if default_years >= 15 else "3Y")

    def _apply_quick():
        days = QUICK_RANGES[ss[f"{key}_q"]]
        ss[key] = (lo if days is None else max(lo, hi - timedelta(days=days)), hi)

    st.radio("Quick range", list(QUICK_RANGES), index=list(QUICK_RANGES).index(default_label), horizontal=True,
             key=f"{key}_q", on_change=_apply_quick, help="Jump to the last month / quarter / … of the data, or show everything.")
    if key in ss:   # the data range can change (asset group, mode); never hand the slider a stale out-of-range value
        a, b = ss[key]
        ss[key] = (min(max(a, lo), hi), min(max(b, lo), hi))
    d0 = lo if QUICK_RANGES[default_label] is None else max(lo, hi - timedelta(days=QUICK_RANGES[default_label]))
    v = st.slider("Display window", min_value=lo, max_value=hi, value=(d0, hi), key=key, format="YYYY-MM-DD")
    return pd.Timestamp(v[0]), pd.Timestamp(v[1])
