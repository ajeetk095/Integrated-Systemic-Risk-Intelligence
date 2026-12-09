"""
Optional market-data connectors that activate only when their key is present in
env vars / Streamlit secrets:

  EIA_API_KEY, ALPHAVANTAGE_API_KEY, FMP_API_KEY, POLYGON_API_KEY, OILPRICEAPI_API_KEY
  (FRED_API_KEY is handled in fred_data.py.)

Rules: keys are never logged or shown (errors are scrubbed); a failing provider
raises ProviderError — nothing is ever substituted with invented values; every
result carries provenance (SeriesMeta). Endpoints follow each vendor's public
docs; live behaviour depends on your plan and can only be confirmed with your keys.
"""
from __future__ import annotations

import requests
import pandas as pd

from ..utils.config import get_secret
from ..utils.logging_config import get_logger, redact
from .data_cache import DiskCache
from .providers import DataStatus, ProviderError, SeriesMeta, SeriesResult, status_for, utc_now, with_retry

log = get_logger(__name__)
_cache = DiskCache(ttl_hours=1.0)   # short TTL: these feeds are for current prices
TIMEOUT = 25

KEYS = {
    "FRED": "FRED_API_KEY", "EIA": "EIA_API_KEY", "Alpha Vantage": "ALPHAVANTAGE_API_KEY",
    "FMP": "FMP_API_KEY", "Polygon": "POLYGON_API_KEY", "OilPriceAPI": "OILPRICEAPI_API_KEY",
}


def key_status() -> dict[str, bool]:
    """Which providers are configured (never returns the key itself)."""
    return {name: bool(get_secret(env)) for name, env in KEYS.items()}


def _need(env: str) -> str:
    k = get_secret(env)
    if not k:
        raise ProviderError(f"{env} is not configured (add it to Streamlit secrets).")
    return k


def _scrub(text: str, key: str) -> str:
    return redact(str(text)).replace(key, "***")


def _get(url: str, key: str, *, params=None, headers=None) -> requests.Response:
    """GET with scrubbed errors so a key can never leak through an exception message."""
    try:
        r = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
    except requests.RequestException as exc:
        raise ProviderError(_scrub(f"{type(exc).__name__}: {exc}", key)) from None
    if r.status_code in (401, 403):
        raise ProviderError(f"Authentication/plan error (HTTP {r.status_code}) — check the key and your plan's access.")
    if r.status_code == 402:
        raise ProviderError("HTTP 402 — this endpoint requires a paid plan.")
    if r.status_code == 429:
        raise ProviderError("Rate limit reached (HTTP 429) — wait and retry.")
    if r.status_code >= 400:
        raise ProviderError(f"HTTP {r.status_code} from provider.")
    return r


def _retry(fn, name: str):
    # ProviderError from auth/plan problems is not transient; retrying only wastes quota.
    try:
        return fn()
    except ProviderError:
        raise
    except Exception:  # noqa: BLE001
        return with_retry(fn, name, retries=2)


def _finish(s: pd.Series, source: str, ident: str, name: str, units: str, freq: str, end: str | None,
            note: str = "", transforms: list[str] | None = None) -> SeriesResult:
    s = s.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if s.empty:
        raise ProviderError(f"{source} returned no usable observations for {ident}.")
    meta = SeriesMeta(source=source, identifier=ident, name=name, frequency=freq, units=units,
                      status=status_for(s.index.max(), pd.Timestamp(end) if end else None), retrieved_at=utc_now(),
                      first_obs=str(s.index.min().date()), last_obs=str(s.index.max().date()), n_obs=int(len(s)),
                      transformations=transforms or [], note=note)
    return SeriesResult(s.rename(ident), meta)


def _cached(kind: str, *parts):
    hit = _cache.get(kind, *parts)
    if hit is None:
        return None
    df, m = hit
    meta = SeriesMeta(**{k: v for k, v in m.items() if k in SeriesMeta.__dataclass_fields__})
    meta.status = DataStatus.CACHED
    return SeriesResult(df.iloc[:, 0], meta)


def _store(kind: str, res: SeriesResult, *parts) -> None:
    _cache.set(res.data.to_frame(), {**res.meta.to_dict(), "transformations": res.meta.transformations}, kind, *parts)


# ----------------------------------------------------------------------------- EIA (API v2)
EIA_URL = "https://api.eia.gov/v2/petroleum/pri/spt/data/"
EIA_SERIES = {"RWTC": "WTI crude spot, Cushing OK ($/bbl)", "RBRTE": "Brent crude spot, Europe ($/bbl)"}


def fetch_eia_spot(series: str, start: str, end: str, use_cache: bool = True) -> SeriesResult:
    if use_cache and (h := _cached("eia", series, start, end)):
        return h
    key = _need("EIA_API_KEY")

    def _go():
        params = {"frequency": "daily", "data[0]": "value", "facets[series][]": series, "start": start, "end": end,
                  "sort[0][column]": "period", "sort[0][direction]": "asc", "length": 5000}
        j = _get(EIA_URL, key, params=params, headers={"X-Api-Key": key}).json()
        rows = j.get("response", {}).get("data", [])
        if not rows:
            raise ProviderError(f"EIA returned no rows for {series} in {start}..{end}.")
        return pd.Series(pd.to_numeric([r["value"] for r in rows], errors="coerce"),
                         index=pd.to_datetime([r["period"] for r in rows]))

    res = _finish(_retry(_go, f"EIA {series}"), "U.S. EIA Open Data API v2", series, EIA_SERIES.get(series, series),
                  "USD per barrel", "daily", end, "Official spot series, published with a delay of days — not a live quote.",
                  ["string values converted to numeric"])
    _store("eia", res, series, start, end)
    return res


# ----------------------------------------------------------------------------- Alpha Vantage
AV_URL = "https://www.alphavantage.co/query"


def fetch_alphavantage_daily(symbol: str, start: str | None = None, end: str | None = None, use_cache: bool = True) -> SeriesResult:
    if use_cache and (h := _cached("av", symbol, start, end)):
        return h
    key = _need("ALPHAVANTAGE_API_KEY")

    def _go():
        j = _get(AV_URL, key, params={"function": "TIME_SERIES_DAILY", "symbol": symbol, "outputsize": "compact",
                                       "apikey": key}).json()
        # Alpha Vantage reports quota/plan problems inside HTTP 200 bodies.
        for k in ("Error Message", "Information", "Note"):
            if k in j:
                raise ProviderError(f"Alpha Vantage: {_scrub(j[k], key)[:200]}")
        ts = j.get("Time Series (Daily)")
        if not ts:
            raise ProviderError(f"Alpha Vantage returned no daily series for {symbol}.")
        return pd.Series({pd.Timestamp(d): float(v["4. close"]) for d, v in ts.items()})

    s = _retry(_go, f"AlphaVantage {symbol}")
    if start:
        s = s[s.index >= pd.Timestamp(start)]
    if end:
        s = s[s.index <= pd.Timestamp(end)]
    res = _finish(s, "Alpha Vantage TIME_SERIES_DAILY", symbol, f"{symbol} daily close (unadjusted)", "USD", "daily", end,
                  "Free tier returns only the latest ~100 trading days and is unadjusted for dividends.")
    _store("av", res, symbol, start, end)
    return res


# ----------------------------------------------------------------------------- FMP (stable API)
FMP_URL = "https://financialmodelingprep.com/stable/historical-price-eod/light"


def fetch_fmp_eod(symbol: str, start: str, end: str, use_cache: bool = True) -> SeriesResult:
    if use_cache and (h := _cached("fmp", symbol, start, end)):
        return h
    key = _need("FMP_API_KEY")

    def _go():
        j = _get(FMP_URL, key, params={"symbol": symbol, "from": start, "to": end, "apikey": key}).json()
        if isinstance(j, dict):  # error payloads are objects
            raise ProviderError(f"FMP: {_scrub(j.get('Error Message') or j.get('message') or j, key)[:200]}")
        if not j:
            raise ProviderError(f"FMP returned no rows for {symbol} in {start}..{end}.")
        px = [r.get("price", r.get("close")) for r in j]
        return pd.Series(pd.to_numeric(px, errors="coerce"), index=pd.to_datetime([r["date"] for r in j]))

    res = _finish(_retry(_go, f"FMP {symbol}"), "Financial Modeling Prep (stable EOD light)", symbol,
                  f"{symbol} end-of-day price", "USD", "daily", end, "Plan limits on history length and symbols apply.")
    _store("fmp", res, symbol, start, end)
    return res


# ----------------------------------------------------------------------------- Polygon
POLY_URL = "https://api.polygon.io/v2/aggs/ticker/{t}/range/1/day/{a}/{b}"


def fetch_polygon_daily(symbol: str, start: str, end: str, use_cache: bool = True) -> SeriesResult:
    if use_cache and (h := _cached("poly", symbol, start, end)):
        return h
    key = _need("POLYGON_API_KEY")

    def _go():
        j = _get(POLY_URL.format(t=symbol, a=start, b=end), key,
                 params={"adjusted": "true", "sort": "asc", "limit": 50000},
                 headers={"Authorization": f"Bearer {key}"}).json()
        if j.get("status") not in ("OK", "DELAYED"):
            raise ProviderError(f"Polygon: {_scrub(j.get('error') or j.get('message') or j.get('status'), key)[:200]}")
        r = j.get("results") or []
        if not r:
            raise ProviderError(f"Polygon returned no bars for {symbol} in {start}..{end}.")
        return pd.Series([x["c"] for x in r], index=pd.to_datetime([x["t"] for x in r], unit="ms").normalize())

    res = _finish(_retry(_go, f"Polygon {symbol}"), "Polygon.io aggregates (adjusted)", symbol,
                  f"{symbol} daily close", "USD", "daily", end,
                  "Free plans are limited in history and request rate; recent data may be delayed.",
                  ["adjusted=true (splits)"])
    _store("poly", res, symbol, start, end)
    return res


# ----------------------------------------------------------------------------- OilPriceAPI
OPA_BASE = "https://api.oilpriceapi.com/v1/prices"
OPA_CODES = {"WTI_USD": "WTI crude", "BRENT_CRUDE_USD": "Brent crude", "NATURAL_GAS_USD": "Natural gas"}


def _opa_headers(key: str) -> dict:
    return {"Authorization": f"Token {key}"}


def fetch_oilprice_latest(codes: list[str]) -> pd.DataFrame:
    """Latest quotes. Returns one row per code incl. the provider's own data_status (stale flag)."""
    key = _need("OILPRICEAPI_API_KEY")

    def _go():
        j = _get(f"{OPA_BASE}/latest", key, params={"by_code": ",".join(codes)}, headers=_opa_headers(key)).json()
        d = j.get("data") or {}
        items = d.get("prices") or ([d] if "price" in d else [])
        if not items:
            raise ProviderError(f"OilPriceAPI returned no prices (missing: {d.get('missing')}).")
        return items

    items = _retry(_go, "OilPriceAPI latest")
    df = pd.DataFrame([{"code": i.get("code"), "price": i.get("price"), "currency": i.get("currency"),
                        "unit": i.get("unit"), "data_status": i.get("data_status", "unknown"),
                        "source": i.get("source"), "retrieved_at": utc_now()} for i in items])
    return df


def fetch_oilprice_history(code: str, start: str, end: str, use_cache: bool = True) -> SeriesResult:
    if use_cache and (h := _cached("opa", code, start, end)):
        return h
    key = _need("OILPRICEAPI_API_KEY")

    def _go():
        out, page = [], 1
        while page <= 10:
            r = _get(f"{OPA_BASE}/historical", key, headers=_opa_headers(key),
                     params={"by_code": code, "start_date": start, "end_date": end, "interval": "daily",
                             "per_page": 500, "page": page})
            prices = (r.json().get("data") or {}).get("prices") or []
            out += prices
            total_pages = int(r.headers.get("X-Total-Pages", 1) or 1)
            if page >= total_pages or not prices:
                break
            page += 1
        if not out:
            raise ProviderError(f"OilPriceAPI returned no history for {code}.")
        return pd.Series([p["price"] for p in out], index=pd.to_datetime([p["created_at"] for p in out]).tz_localize(None).normalize())

    s = _retry(_go, f"OilPriceAPI {code}")
    s = s.groupby(level=0).last()
    res = _finish(s, "OilPriceAPI /v1/prices/historical (daily)", code, OPA_CODES.get(code, code), "USD", "daily", end,
                  "History requires a paid plan; free plans return HTTP 402.")
    _store("opa", res, code, start, end)
    return res
