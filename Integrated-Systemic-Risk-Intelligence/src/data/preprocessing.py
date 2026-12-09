"""
Builds the aligned model dataset from raw provider data.

Alignment rule (same as the notebook): equity returns define the trading
calendar; FRED series are forward-filled onto it (FRED has bank holidays that
differ from NYSE) with a 5-day limit so long outages surface as gaps instead
of stale values. Rows with any missing model column are dropped (inner join),
which matches the notebook's `rets.join(credit, how="inner").dropna()`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ..utils.config import CORE_FRED
from ..utils.logging_config import get_logger
from .credit_data import build_credit_block
from .data_validation import quality_report, validate_return_matrix
from .fred_data import fetch_many
from .funding_data import build_funding_block
from .market_data import fetch_prices, log_returns
from .providers import DataStatus, SeriesMeta
from .synthetic import notebook_synthetic_dataset

log = get_logger(__name__)
MODEL_COLS = ["credit_spread", "quality_spread", "funding_spread", "xccy_basis_proxy"]


@dataclass
class ModelDataset:
    df: pd.DataFrame                     # returns + model columns, aligned, no NaN
    asset_cols: list[str]
    source_label: str
    status: DataStatus
    metas: list[SeriesMeta] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    aux: pd.DataFrame | None = None      # VIX, raw TED, etc. (not used by core models)
    quality: pd.DataFrame | None = None
    return_issues: list[str] = field(default_factory=list)

    @property
    def is_simulated(self) -> bool:
        return self.status == DataStatus.SIMULATED


def align_to_calendar(returns: pd.DataFrame, fred_block: pd.DataFrame, ffill_limit: int = 5) -> pd.DataFrame:
    block = fred_block.reindex(fred_block.index.union(returns.index)).sort_index().ffill(limit=ffill_limit)
    return returns.join(block.reindex(returns.index), how="inner")


def build_real_dataset(tickers: list[str], start: str, end: str, funding_choice: str = "cp_bill") -> ModelDataset:
    px_res = fetch_prices(tickers, start, end)
    rets = log_returns(px_res.data[tickers]).dropna()
    fred, metas, errors = fetch_many(CORE_FRED, start, end)
    if fred.empty:
        raise RuntimeError(f"All FRED downloads failed: {errors}")
    credit, n1 = build_credit_block(fred)
    funding, n2 = build_funding_block(fred, credit["quality_spread"], funding_choice)
    block = credit.join(funding)
    df = align_to_calendar(rets, block)
    # The xccy proxy must be rebuilt on the aligned calendar to mirror the notebook,
    # where it was computed on the FRED calendar before the join; we keep the FRED-
    # calendar version (already in `block`) for fidelity.
    df = df[tickers + MODEL_COLS].dropna()
    if len(df) < 400:
        raise RuntimeError(f"Merged dataset too small ({len(df)} rows) after alignment.")
    aux_cols = [c for c in ["VIXCLS", "TEDRATE", "DCPF3M", "DTB3", "DBAA", "DAAA", "BAA10Y"] if c in fred]
    aux = fred[aux_cols].reindex(df.index, method="ffill") if aux_cols else None
    statuses = [m.status for m in metas] + [px_res.meta.status]
    status = DataStatus.CACHED if all(s == DataStatus.CACHED for s in statuses) else (
        DataStatus.LATEST if DataStatus.LATEST in statuses else DataStatus.HISTORICAL)
    return ModelDataset(
        df=df, asset_cols=tickers,
        source_label="REAL — Yahoo Finance ETFs + FRED (Moody's credit spreads, CP/T-bill funding)",
        status=status, metas=[px_res.meta] + metas, errors=errors, notes=n1 + n2, aux=aux,
        quality=quality_report(df), return_issues=validate_return_matrix(df[tickers]),
    )


def build_simulated_dataset(tickers: list[str] | None = None) -> ModelDataset:
    df, cols = notebook_synthetic_dataset()
    tickers = tickers or cols
    meta = SeriesMeta(
        source="CRGWP1.ipynb synthetic generator (seed 42)", identifier="notebook_synthetic",
        name="Calibrated synthetic dataset", frequency="business days", units="log returns / percent",
        status=DataStatus.SIMULATED, retrieved_at="generated locally", first_obs=str(df.index.min().date()),
        last_obs=str(df.index.max().date()), n_obs=len(df),
        transformations=["stress ramps injected at the three crisis windows"],
        note="SIMULATED: reproduces the submitted notebook/report numbers. NOT empirical evidence.",
    )
    out = df[tickers + MODEL_COLS + ["ig_oas", "hy_oas"]]
    return ModelDataset(
        df=out, asset_cols=tickers, source_label="SIMULATED — notebook synthetic fallback (reproduction mode)",
        status=DataStatus.SIMULATED, metas=[meta],
        notes=["credit_spread = synthetic IG OAS; quality_spread = synthetic HY − IG; funding_spread = synthetic TED"],
        quality=quality_report(out[tickers + MODEL_COLS]), return_issues=validate_return_matrix(out[tickers]),
    )
