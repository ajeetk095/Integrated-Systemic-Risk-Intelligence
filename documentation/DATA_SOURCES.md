# Data Sources

| Source | Content | Access | Status label |
|---|---|---|---|
| Yahoo Finance (yfinance) | Adjusted close, 10 sector/asset ETFs | unofficial API, end-of-day | Latest / Historical / Cached |
| FRED | BAA10Y, DBAA, DAAA, DCPF3M, DTB3, TEDRATE, VIXCLS (+ optional BAML OAS, DGS10, DGS2, DFF, NFCI) | FRED API if `FRED_API_KEY` set, else public `fredgraph.csv` | same |
| Notebook generator | Synthetic panel, seed 42 | local | **SIMULATED** |

Nothing is real-time. A failed provider produces a visible error naming the series; the app never fills gaps with invented values.

## Substitutions (documented, not hidden)
- IG OAS → `BAA10Y`; HY−IG → `DBAA − DAAA`; TED → `DCPF3M − DTB3` (or `TEDRATE` through Jan 2022).
- Reason: FRED serves only ~3 years of ICE BofA OAS history and TEDRATE ended with LIBOR (Jan 2022).
- Cross-currency basis: credit-derived proxy `−0.15 × 5-day rolling std of Δquality_spread`; no free daily basis series.
Cache: `data/cache/` (parquet + JSON, 12 h TTL, git-ignored).

## Optional connectors (`src/data/extra_providers.py`, page *Data Connectors*)
| Secret | Provider | Endpoint used | Notes |
|---|---|---|---|
| `EIA_API_KEY` | U.S. EIA Open Data v2 | `petroleum/pri/spt` (WTI `RWTC`, Brent `RBRTE`) | official, published with a delay |
| `OILPRICEAPI_API_KEY` | OilPriceAPI | `/v1/prices/latest`, `/v1/prices/historical` | history needs a paid plan; provider `data_status` shown |
| `ALPHAVANTAGE_API_KEY` | Alpha Vantage | `TIME_SERIES_DAILY` (compact) | unadjusted; quota errors arrive inside HTTP 200 and are surfaced |
| `FMP_API_KEY` | Financial Modeling Prep | `/stable/historical-price-eod/light` | plan limits apply |
| `POLYGON_API_KEY` | Polygon.io | `/v2/aggs/ticker/{t}/range/1/day/...` | split-adjusted; free tier limited |
| `FRED_API_KEY` | FRED | existing pipeline | used automatically when set |
These feeds are for monitoring and cross-checking; they are **not** inputs to the estimated models.
Endpoint shapes follow vendor documentation; they have **not** been exercised against live accounts from the build sandbox.
