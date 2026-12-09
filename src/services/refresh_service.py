"""
Data refresh controls and an offline pre-fetch CLI.

In the app: `refresh_all()` clears Streamlit's memory caches and the disk
cache so the next page load downloads fresh data.

CLI (run locally, optional):
    python -m src.services.refresh_service --start 2006-01-01
pre-downloads the default dataset into data/cache/ and prints a quality report.
"""
from __future__ import annotations

import argparse
from datetime import date

from ..data.data_cache import DiskCache
from ..utils.config import EQUITY_TICKERS


def refresh_all() -> int:
    n = DiskCache().clear()
    try:
        import streamlit as st

        st.cache_data.clear()
    except Exception:
        pass
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-fetch live data into the local cache.")
    ap.add_argument("--start", default="2006-01-01")
    ap.add_argument("--end", default=str(date.today()))
    ap.add_argument("--funding", default="cp_bill", choices=["cp_bill", "ted"])
    a = ap.parse_args()
    from ..data.preprocessing import build_real_dataset

    ds = build_real_dataset(EQUITY_TICKERS, a.start, a.end, a.funding)
    print(ds.source_label, ds.status.value, ds.df.shape)
    print(ds.quality)
    if ds.errors:
        print("Provider errors:", ds.errors)


if __name__ == "__main__":
    main()
