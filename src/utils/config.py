"""
Central configuration.

Every tunable used by the research models lives here so that (a) the
notebook-faithful defaults are documented in one place and (b) the UI and
tests reference the same values. Secrets are NEVER stored here; they are read
at runtime from environment variables or Streamlit secrets via `get_secret`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ.get("SRI_CACHE_DIR", PROJECT_ROOT / "data" / "cache"))

APP_NAME = "Systemic Risk Intelligence"
APP_TAGLINE = "AI-Integrated Early Warning Platform"
APP_SHORT = "SIREN"  # Systemic Intelligence and Risk Early-warning Network

# --------------------------------------------------------------------------
# Research universe (identical to CRGWP1.ipynb, cell 6)
# --------------------------------------------------------------------------
EQUITY_TICKERS: list[str] = ["XLF", "XLK", "XLE", "XLI", "XLY", "XLP", "XLV", "XLU", "GLD", "TLT"]

ASSET_GROUPS: dict[str, list[str]] = {
    "Full cross-section (10 ETFs, notebook default)": EQUITY_TICKERS,
    "US equity sectors only (8)": ["XLF", "XLK", "XLE", "XLI", "XLY", "XLP", "XLV", "XLU"],
    "Cyclical sectors (XLF, XLK, XLE, XLI, XLY)": ["XLF", "XLK", "XLE", "XLI", "XLY"],
    "Defensive + safe havens (XLP, XLV, XLU, GLD, TLT)": ["XLP", "XLV", "XLU", "GLD", "TLT"],
}

TICKER_NAMES: dict[str, str] = {
    "XLF": "Financials", "XLK": "Technology", "XLE": "Energy", "XLI": "Industrials",
    "XLY": "Consumer Discretionary", "XLP": "Consumer Staples", "XLV": "Health Care",
    "XLU": "Utilities", "GLD": "Gold", "TLT": "20Y+ US Treasuries",
}

NOTEBOOK_START = "2006-01-01"
NOTEBOOK_END = "2021-06-30"

# Stress windows exactly as defined in the notebook (cell 6)
STRESS_WINDOWS: dict[str, tuple[str, str]] = {
    "Aug 2007 Quant Crisis": ("2007-08-01", "2007-08-31"),
    "2008 GFC": ("2008-09-01", "2008-11-30"),
    "March 2020 COVID": ("2020-02-15", "2020-04-15"),
}

CRISIS_NOTES: dict[str, str] = {
    "Aug 2007 Quant Crisis": (
        "Rapid deleveraging of crowded quantitative equity market-neutral strategies in the week of "
        "6–10 Aug 2007 (Khandani & Lo, 2007), coinciding with the first interbank funding squeeze "
        "after BNP Paribas froze three funds on 9 Aug 2007."
    ),
    "2008 GFC": (
        "Acute phase following the Lehman Brothers bankruptcy (15 Sep 2008): money-market fund run, "
        "interbank funding freeze and record credit-spread widening."
    ),
    "March 2020 COVID": (
        "Pandemic shock: fastest S&P 500 drawdown on record, dash-for-cash in Treasury and commercial "
        "paper markets, resolved by Federal Reserve facilities announced 15–23 Mar 2020."
    ),
}

# --------------------------------------------------------------------------
# FRED series. NOTE (verified Dec 2026): ICE BofA OAS series on FRED are
# limited to the most recent 3 years since April 2026, and TEDRATE was
# discontinued on 2022-01-21 (LIBOR removal). The notebook's FRED pull
# therefore cannot return 2006–2021 OAS history any more. We substitute
# series with full daily history and document the substitution.
# --------------------------------------------------------------------------
FRED_SERIES: dict[str, dict] = {
    "BAA10Y": {"name": "Moody's Baa yield minus 10Y Treasury", "units": "percent", "category": "credit",
               "role": "credit_spread (IG/BBB credit spread; replaces ICE BofA IG OAS)"},
    "DBAA": {"name": "Moody's seasoned Baa corporate bond yield", "units": "percent", "category": "credit",
             "role": "quality spread input"},
    "DAAA": {"name": "Moody's seasoned Aaa corporate bond yield", "units": "percent", "category": "credit",
             "role": "quality spread input"},
    "DCPF3M": {"name": "90-day AA financial commercial paper rate", "units": "percent", "category": "funding",
               "role": "funding spread input (bank unsecured funding cost)"},
    "DTB3": {"name": "3-month Treasury bill secondary market rate", "units": "percent", "category": "funding",
             "role": "funding spread input (risk-free leg)"},
    "TEDRATE": {"name": "TED spread (3M LIBOR − 3M T-bill), DISCONTINUED 2022-01-21", "units": "percent",
                "category": "funding", "role": "historical funding stress (notebook series)"},
    "VIXCLS": {"name": "CBOE Volatility Index (VIX)", "units": "index points", "category": "market",
               "role": "implied volatility monitor"},
    "BAMLC0A0CM": {"name": "ICE BofA US Corporate IG OAS (FRED: last 3 years only)", "units": "percent",
                   "category": "credit", "role": "live IG OAS monitor (notebook series)"},
    "BAMLH0A0HYM2": {"name": "ICE BofA US High Yield OAS (FRED: last 3 years only)", "units": "percent",
                     "category": "credit", "role": "live HY OAS monitor (notebook series)"},
    "DGS10": {"name": "10-year Treasury constant maturity", "units": "percent", "category": "macro", "role": "rates"},
    "DGS2": {"name": "2-year Treasury constant maturity", "units": "percent", "category": "macro", "role": "rates"},
    "DFF": {"name": "Effective federal funds rate", "units": "percent", "category": "macro", "role": "policy rate"},
    "NFCI": {"name": "Chicago Fed National Financial Conditions Index (weekly)", "units": "index (0 = average)",
             "category": "macro", "role": "financial conditions"},
}

CORE_FRED = ["BAA10Y", "DBAA", "DAAA", "DCPF3M", "DTB3", "TEDRATE", "VIXCLS"]
LIVE_FRED = ["BAMLC0A0CM", "BAMLH0A0HYM2", "DGS10", "DGS2", "DFF", "NFCI"]

FUNDING_CHOICES = {
    "CP − T-bill spread (DCPF3M − DTB3, 1997–present)": "cp_bill",
    "TED spread (TEDRATE, 1986 – Jan 2022, notebook series)": "ted",
}


# --------------------------------------------------------------------------
# Model parameters (notebook defaults)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelParams:
    ar_window: int = 60
    n_components_frac: float = 0.2
    z_window: int = 252
    credit_speed_window: int = 10
    sri_threshold_q: float = 0.90
    sri_threshold_window: int = 252
    corr_window: int = 60
    quantiles: tuple = (0.90, 0.95, 0.99)
    qr_train_frac: float = 0.70
    credit_loss_horizon: int = 10
    garch_assets: int = 5
    ewma_lambda: float = 0.94
    funding_z_threshold: float = 1.0
    channel2_credit_z: float = 1.0
    channel2_corr_z: float = 0.5
    min_channels: int = 2
    var_window: int = 250
    var_conf: float = 0.99
    lead_lookback: int = 60
    drawdown_threshold: float = -0.05
    drawdown_lookahead: int = 20
    boot_n: int = 1000
    boot_block: int = 5
    boot_seed: int = 7
    calm_baseline: tuple = ("2014-01-02", "2014-03-28")
    # faithful=True reproduces the notebook exactly, including its look-ahead
    # issues; faithful=False applies the documented corrections (AUDIT F1–F3).
    faithful: bool = False
    extra: dict = field(default_factory=dict)


DEFAULT_PARAMS = ModelParams()

# User-adjustable parameters: name -> (label, min, max, step, help). Defaults come from ModelParams.
# Used by the sidebar controls AND to validate overrides, so a hand-edited value can never leave these bounds.
PARAM_SPECS = {
    "ar_window": ("Absorption-ratio window (days)", 30, 120, 5, "Rolling window for the PCA absorption ratio."),
    "z_window": ("Z-score window (days)", 126, 504, 21, "History used to standardise AR, credit speed and funding."),
    "sri_threshold_q": ("SRI flag percentile", 0.80, 0.99, 0.01, "SRI is flagged above this rolling percentile."),
    "corr_window": ("Correlation window (days)", 30, 120, 5, "Window for the average pairwise correlation."),
    "funding_z_threshold": ("Funding-stress z threshold", 0.5, 2.5, 0.1, "Channel 3 fires above this composite z-score."),
    "min_channels": ("Channels needed for a warning", 1, 3, 1, "Integrated warning when at least this many of 3 channels agree."),
    "var_conf": ("VaR confidence", 0.95, 0.995, 0.005, "Confidence of the traditional-VaR benchmark."),
}
NOTEBOOK_PARAMS = ModelParams(faithful=True)

RISK_LEVELS = ["Normal", "Elevated", "High", "Critical"]
RISK_COLORS = {"Normal": "#2FBF71", "Elevated": "#E8B931", "High": "#F07B3F", "Critical": "#E5484D",
               "Not available": "#8A94A6"}

DISCLAIMER = (
    "Research and educational tool built for the MScFE 692 Capstone Review (WorldQuant University). "
    "Not investment advice, not a regulatory model, and not independently audited. Signals are "
    "monitoring indicators, not predictions or trading recommendations."
)


def get_secret(name: str, default: str | None = None) -> str | None:
    """Read a secret from env vars first, then Streamlit secrets. Never logs values."""
    for n in (name, *SECRET_ALIASES.get(name, ())):
        val = os.environ.get(n)
        if val and val.strip():
            return val.strip().strip('"').strip("'")
    try:
        import streamlit as st  # local import: modules must work without Streamlit

        flat = _flatten_secrets(st.secrets)
        # File-only aliases (generic names such as user/password/host). They are never looked up in the
        # environment, where e.g. USER or HOST mean something else.
        for n in (name, *SECRET_ALIASES.get(name, ())):
            v = flat.get(n.lower())
            if v is not None and str(v).strip():
                return str(v).strip()
        # Generic names (user/password/host/...) are only trusted inside a mail-like [section], so an unrelated
        # [database] password can never be mistaken for the SMTP password.
        for sect in MAIL_SECTIONS:
            table = _section(st.secrets, sect)
            for n in SECRET_FILE_ALIASES.get(name, ()):
                v = table.get(n.lower()) if table else None
                if v is not None and str(v).strip():
                    return str(v).strip()
    except Exception:
        pass
    return default


# Alternative names people commonly use. First match wins; the canonical name is always tried first.
SECRET_ALIASES = {
    "SMTP_USER": ("EMAIL_USER", "EMAIL_ADDRESS", "GMAIL_USER", "EMAIL", "SENDER_EMAIL"),
    "SMTP_PASSWORD": ("EMAIL_PASSWORD", "EMAIL_PASS", "SMTP_PASS", "GMAIL_APP_PASSWORD", "APP_PASSWORD"),
    "SMTP_HOST": ("EMAIL_HOST", "MAIL_SERVER"),
    "SMTP_PORT": ("EMAIL_PORT", "MAIL_PORT"),
    "CONTACT_RECIPIENT": ("RECIPIENT_EMAIL", "CONTACT_EMAIL", "TO_EMAIL", "RECEIVER_EMAIL"),
    "LLM_API_KEY": ("OPENROUTER_API_KEY", "OPENROUTER_KEY"),
}


SECRET_FILE_ALIASES = {
    "SMTP_USER": ("user", "username"),
    "SMTP_PASSWORD": ("password", "pass"),
    "SMTP_HOST": ("host", "smtp_server", "server"),
    "SMTP_PORT": ("port",),
    "CONTACT_RECIPIENT": ("to_address", "to", "recipient"),
}


MAIL_SECTIONS = ("smtp", "email", "mail", "contact")


def _section(secrets, wanted: str) -> dict:
    try:
        for k, v in secrets.items():
            if str(k).lower() == wanted and hasattr(v, "items"):
                return {str(kk).lower(): vv for kk, vv in v.items()}
    except Exception:  # noqa: BLE001
        pass
    return {}


def _flatten_secrets(secrets, _depth: int = 0) -> dict:
    """Lower-cased name -> value, including keys that ended up inside a [section] table
    (a very common secrets.toml mistake: anything written after a [header] becomes nested)."""
    out: dict = {}
    try:
        items = list(secrets.items())
    except Exception:
        return out
    for k, v in items:
        if hasattr(v, "items") and _depth < 3:
            for kk, vv in _flatten_secrets(v, _depth + 1).items():
                out.setdefault(kk, vv)
        else:
            out[str(k).lower()] = v
    return out


# Public developer profile — edit these values to change the footer and the Developer page. Not secrets.
DEVELOPER = {
    "name": "Ajeet Kumar",
    "linkedin": "https://www.linkedin.com/in/ajeek095/",
    "email": "ajeetk095@gmail.com",
    "github": "https://github.com/ajeetk095",
    "repo": "https://github.com/ajeetk095/Integrated-Systemic-Risk-Intelligence",
}
