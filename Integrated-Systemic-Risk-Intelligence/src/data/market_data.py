"""
Yahoo Finance provider (yfinance) for the ETF cross-section.

Prices are dividend/split adjusted (`auto_adjust=True`, as in the notebook).
Yahoo data is end-of-day and may be delayed; the app labels it
"Latest available", never "real-time".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.logging_config import get_logger
from .data_cache import DiskCache
from .providers import DataStatus, ProviderError, SeriesMeta, SeriesResult, status_for, utc_now, with_retry

log = get_logger(__name__)
_cache = DiskCache()


def fetch_prices(tickers: list[str], start: str, end: str, use_cache: bool = True) -> SeriesResult:
    tickers = sorted(set(tickers))
    if use_cache:
        hit = _cache.get("yahoo", ",".join(tickers), start, end)
        if hit is not None:
            df, meta = hit
            m = SeriesMeta(**{k: v for k, v in meta.items() if k in SeriesMeta.__dataclass_fields__})
            m.status = DataStatus.CACHED
            return SeriesResult(df, m)

    def _dl():
        import yfinance as yf

        # yfinance `end` is exclusive -> add one day so the requested end date is included
        end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        raw = yf.download(tickers, start=start, end=end_excl, progress=False, auto_adjust=True,
                          threads=True, group_by="column")
        if raw is None or raw.empty:
            raise ProviderError("Yahoo Finance returned an empty response")
        px = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
        px = px.dropna(how="all")
        missing = [t for t in tickers if t not in px.columns or px[t].dropna().empty]
        if missing:
            raise ProviderError(f"Yahoo Finance returned no data for {missing}")
        if len(px) < 300:
            raise ProviderError(f"Yahoo Finance returned insufficient rows ({len(px)})")
        return px

    px = with_retry(_dl, "Yahoo Finance download")
    px.index = pd.to_datetime(px.index).tz_localize(None)
    px = px[~px.index.duplicated(keep="last")].sort_index()
    meta = SeriesMeta(
        source="Yahoo Finance via yfinance", identifier=",".join(tickers), name="Adjusted close prices",
        frequency="daily (trading days)", units="USD", status=status_for(px.index.max(), pd.Timestamp(end)),
        retrieved_at=utc_now(), first_obs=str(px.index.min().date()), last_obs=str(px.index.max().date()),
        n_obs=int(len(px)), transformations=["auto_adjust=True (splits/dividends)", "tz removed", "duplicates dropped"],
        note="End-of-day data; may be delayed. Unofficial API — subject to Yahoo availability.",
    )
    _cache.set(px, {**meta.to_dict(), "transformations": meta.transformations}, "yahoo", ",".join(tickers), start, end)
    return SeriesResult(px, meta)


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns, identical to the notebook: log(P_t / P_{t-1}), first row dropped."""
    return np.log(prices / prices.shift(1)).iloc[1:]
