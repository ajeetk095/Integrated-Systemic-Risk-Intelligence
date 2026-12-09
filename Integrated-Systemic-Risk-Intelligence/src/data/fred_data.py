"""
FRED provider.

Uses the official FRED API when `FRED_API_KEY` is configured (env var or
Streamlit secret) and otherwise the public `fredgraph.csv` download endpoint,
which needs no key. FRED encodes missing values as "." — these are converted
to NaN, never forward-filled here (alignment happens in preprocessing).
"""
from __future__ import annotations

import io

import pandas as pd
import requests

from ..utils.config import FRED_SERIES, get_secret
from ..utils.logging_config import get_logger
from .data_cache import DiskCache
from .providers import DataStatus, ProviderError, SeriesMeta, SeriesResult, status_for, utc_now, with_retry

log = get_logger(__name__)

FRED_API = "https://api.stlouisfed.org/fred/series/observations"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
TIMEOUT = 25
_cache = DiskCache()


def _parse_values(dates, values, series_id: str) -> pd.Series:
    s = pd.Series(pd.to_numeric(pd.Series(values).replace(".", None), errors="coerce").values,
                  index=pd.to_datetime(dates), name=series_id)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _fetch_api(series_id: str, start: str, end: str, key: str) -> pd.Series:
    params = {"series_id": series_id, "api_key": key, "file_type": "json",
              "observation_start": start, "observation_end": end}
    r = requests.get(FRED_API, params=params, timeout=TIMEOUT)
    if r.status_code == 429:
        raise ProviderError("FRED rate limit (HTTP 429)")
    r.raise_for_status()
    obs = r.json().get("observations", [])
    return _parse_values([o["date"] for o in obs], [o["value"] for o in obs], series_id)


def _fetch_csv(series_id: str, start: str, end: str) -> pd.Series:
    r = requests.get(FRED_CSV, params={"id": series_id, "cosd": start, "coed": end}, timeout=TIMEOUT)
    if r.status_code == 429:
        raise ProviderError("FRED rate limit (HTTP 429)")
    r.raise_for_status()
    raw = pd.read_csv(io.StringIO(r.text))
    if raw.shape[1] < 2:
        raise ProviderError(f"Unexpected FRED CSV layout for {series_id}")
    return _parse_values(raw.iloc[:, 0], raw.iloc[:, 1], series_id)


def fetch_fred_series(series_id: str, start: str, end: str, use_cache: bool = True) -> SeriesResult:
    info = FRED_SERIES.get(series_id, {"name": series_id, "units": "unknown"})
    if use_cache:
        hit = _cache.get("fred", series_id, start, end)
        if hit is not None:
            df, meta = hit
            m = SeriesMeta(**{k: v for k, v in meta.items() if k in SeriesMeta.__dataclass_fields__})
            m.status = DataStatus.CACHED
            return SeriesResult(df.iloc[:, 0].rename(series_id), m)

    key = get_secret("FRED_API_KEY")
    via = "FRED API" if key else "FRED public CSV"

    def _go():
        s = _fetch_api(series_id, start, end, key) if key else _fetch_csv(series_id, start, end)
        if s.dropna().empty:
            raise ProviderError(f"FRED returned no observations for {series_id} in {start}..{end}")
        return s

    s = with_retry(_go, f"{via} {series_id}")
    valid = s.dropna()
    meta = SeriesMeta(
        source=f"Federal Reserve Bank of St. Louis — {via}", identifier=series_id, name=info["name"],
        frequency="weekly" if series_id == "NFCI" else "daily", units=info["units"],
        status=status_for(valid.index.max(), pd.Timestamp(end)), retrieved_at=utc_now(),
        first_obs=str(valid.index.min().date()), last_obs=str(valid.index.max().date()), n_obs=int(len(valid)),
        transformations=["'.' missing markers converted to NaN", "duplicate dates dropped (keep last)"],
    )
    _cache.set(s.to_frame(), {**meta.to_dict(), "transformations": meta.transformations}, "fred", series_id, start, end)
    return SeriesResult(s, meta)


def fetch_many(series_ids: list[str], start: str, end: str) -> tuple[pd.DataFrame, list[SeriesMeta], dict[str, str]]:
    """Fetch several series; failures are reported per-series instead of aborting."""
    frames, metas, errors = {}, [], {}
    for sid in series_ids:
        try:
            res = fetch_fred_series(sid, start, end)
            frames[sid] = res.data
            metas.append(res.meta)
        except Exception as exc:  # noqa: BLE001
            errors[sid] = str(exc)
            log.warning("FRED %s unavailable: %s", sid, exc)
    df = pd.DataFrame(frames) if frames else pd.DataFrame()
    return df, metas, errors
