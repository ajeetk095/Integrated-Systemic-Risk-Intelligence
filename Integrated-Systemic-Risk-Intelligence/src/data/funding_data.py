"""
Funding-stress block.

    funding_spread   — unsecured bank funding cost over the risk-free rate, percent
    xccy_basis_proxy — notebook's cross-currency-basis PROXY (see below)

Funding spread options:
  * "cp_bill": DCPF3M − DTB3 (90-day AA financial CP minus 3M T-bill), daily
    1997–present. Same construction logic as TED (bank funding minus bills)
    but without LIBOR, so it covers both the crisis history and today.
  * "ted": TEDRATE, the notebook's series; discontinued 2022-01-21.

Cross-currency basis: no free daily public series exists (BIS/ICAP data are
licensed). The notebook therefore built a proxy from credit data:
    xccy_proxy = −0.15 × rolling-5d std of Δ(quality spread)
We keep that exact construction for reproducibility but flag that it is
mechanically derived from the credit block, so the "funding" channel is NOT
fully independent of the "credit" channel (AUDIT F6).
"""
from __future__ import annotations

import pandas as pd


def build_funding_block(fred: pd.DataFrame, quality_spread: pd.Series, choice: str = "cp_bill") -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    out = pd.DataFrame(index=fred.index)
    if choice == "ted":
        if "TEDRATE" not in fred or fred["TEDRATE"].dropna().empty:
            raise KeyError("TEDRATE unavailable")
        out["funding_spread"] = fred["TEDRATE"]
        notes.append("funding_spread = TEDRATE (discontinued 2022-01-21; later dates are missing, not filled)")
    else:
        if not {"DCPF3M", "DTB3"}.issubset(fred.columns):
            raise KeyError("DCPF3M and DTB3 are required for the CP − T-bill funding spread")
        out["funding_spread"] = fred["DCPF3M"] - fred["DTB3"]
        notes.append("funding_spread = DCPF3M − DTB3 (AA financial CP − 3M T-bill, %)")
    out["xccy_basis_proxy"] = xccy_basis_proxy(quality_spread.reindex(out.index))
    notes.append("xccy_basis_proxy = −0.15 × 5d rolling std of Δ quality_spread (notebook proxy; credit-derived)")
    return out, notes


def xccy_basis_proxy(quality_spread: pd.Series) -> pd.Series:
    """Exact notebook construction (cell 6), applied to the quality spread."""
    return -0.15 * quality_spread.diff().rolling(5).std().fillna(0)
