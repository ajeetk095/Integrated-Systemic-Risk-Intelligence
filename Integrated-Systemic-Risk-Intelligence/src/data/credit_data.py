"""
Credit-risk block.

Model column contract (used by every model module):
    credit_spread   — investment-grade credit spread level, percent
    quality_spread  — lower-grade minus higher-grade spread differential, percent

Real-data mapping (documented substitution, see documentation/DATA_SOURCES.md):
    credit_spread  = BAA10Y                (Moody's Baa − 10Y UST; notebook used ICE BofA IG OAS)
    quality_spread = DBAA − DAAA           (Moody's Baa − Aaa;   notebook used ICE HY OAS − IG OAS)

Why: since April 2026 FRED only serves the last 3 years of ICE BofA OAS
history, so the notebook's 2006–2021 OAS download returns nothing. Moody's
series have daily history since 1986 and the same economic role.
"""
from __future__ import annotations

import pandas as pd


def build_credit_block(fred: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    out = pd.DataFrame(index=fred.index)
    if "BAA10Y" not in fred:
        raise KeyError("BAA10Y is required for the credit block")
    out["credit_spread"] = fred["BAA10Y"]
    notes.append("credit_spread = BAA10Y (Moody's Baa − 10Y Treasury, %)")
    if {"DBAA", "DAAA"}.issubset(fred.columns):
        out["quality_spread"] = fred["DBAA"] - fred["DAAA"]
        notes.append("quality_spread = DBAA − DAAA (Moody's Baa − Aaa, %)")
    else:
        raise KeyError("DBAA and DAAA are required for the quality spread")
    return out, notes


def build_credit_loss_proxy(quality_spread: pd.Series, horizon: int = 10) -> pd.Series:
    """
    Notebook definition (cell 13): FORWARD `horizon`-day change in the
    lower-minus-higher grade differential. This is a *target* variable; using
    it as a same-day signal leaks future information (AUDIT F1).
    """
    return quality_spread.shift(-horizon) - quality_spread


def trailing_credit_deterioration(quality_spread: pd.Series, horizon: int = 10) -> pd.Series:
    """Look-ahead-free counterpart: change over the PAST `horizon` days (known at t)."""
    return quality_spread - quality_spread.shift(horizon)
