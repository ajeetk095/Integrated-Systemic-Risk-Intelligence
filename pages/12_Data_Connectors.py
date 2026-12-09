import pandas as pd
import streamlit as st

from src.data import extra_providers as xp
from src.data.providers import ProviderError
from src.visualization import charts as ch
from src.visualization.page_assistant import page_assistant
from src.visualization.dashboards import page_setup, show_data, sidebar
from src.visualization.profile import profile_footer

page_setup("Data Connectors", "🔌")
sidebar()
st.title("Data Connectors")
st.caption("Optional providers that switch on when their key is present in Streamlit secrets. Keys are never displayed or "
           "logged. Data here is end-of-day or delayed unless a provider states otherwise; it is shown for monitoring and "
           "cross-checking and is **not** an input to the estimated models.")

today = pd.Timestamp.today().normalize()
tabs = st.tabs(["Connection status", "Energy & oil", "Equity price cross-check"])


def _meta_table(results):
    return pd.DataFrame([r.meta.to_dict() for r in results])[
        ["source", "identifier", "status", "first_obs", "last_obs", "n_obs", "retrieved_at", "note"]]


with tabs[0]:
    ks = xp.key_status()
    st.dataframe(pd.DataFrame({"Provider": list(ks), "Secret name": [xp.KEYS[k] for k in ks],
                               "Status": ["🟢 configured" if v else "⚪ not configured" for v in ks.values()]}),
                 hide_index=True, width="stretch")
    st.markdown("Add missing keys under **Streamlit Cloud → App settings → Secrets** (or `.streamlit/secrets.toml` locally). "
                "“Configured” only means a value exists — validity and plan access are only known when you fetch.")
    if st.button("Test configured connections (one small request each)"):
        tests = {"EIA": lambda: xp.fetch_eia_spot("RWTC", str((today - pd.Timedelta(days=30)).date()), str(today.date()), False),
                 "Alpha Vantage": lambda: xp.fetch_alphavantage_daily("SPY", use_cache=False),
                 "FMP": lambda: xp.fetch_fmp_eod("SPY", str((today - pd.Timedelta(days=14)).date()), str(today.date()), False),
                 "Polygon": lambda: xp.fetch_polygon_daily("SPY", str((today - pd.Timedelta(days=14)).date()), str(today.date()), False),
                 "OilPriceAPI": lambda: xp.fetch_oilprice_latest(["WTI_USD"])}
        rows = []
        for name, fn in tests.items():
            if not ks.get(name):
                rows.append((name, "skipped — no key", ""))
                continue
            try:
                out = fn()
                last = out.meta.last_obs if hasattr(out, "meta") else "latest quote"
                rows.append((name, "✅ OK", f"last observation: {last}"))
            except ProviderError as exc:
                rows.append((name, "❌ failed", str(exc)[:200]))
        st.dataframe(pd.DataFrame(rows, columns=["Provider", "Result", "Detail"]), hide_index=True, width="stretch")

with tabs[1]:
    c1, c2 = st.columns(2)
    start = c1.date_input("From", value=(today - pd.Timedelta(days=365)).date())
    end = c2.date_input("To", value=today.date())
    res = []
    st.subheader("EIA spot prices (official, delayed)")
    if not xp.key_status()["EIA"]:
        st.info("EIA_API_KEY not configured.")
    else:
        sers = st.multiselect("EIA series", list(xp.EIA_SERIES), default=list(xp.EIA_SERIES), format_func=lambda s: xp.EIA_SERIES[s])
        if sers and st.button("Fetch EIA"):
            got = {}
            for s in sers:
                try:
                    r = xp.fetch_eia_spot(s, str(start), str(end))
                    got[s] = r
                except ProviderError as exc:
                    st.warning(f"{s}: {exc}")
            if got:
                df = pd.concat([r.data for r in got.values()], axis=1)
                st.plotly_chart(ch.lines(df, "EIA daily spot prices", "USD per barrel", crises=False), width="stretch")
                st.dataframe(_meta_table(got.values()), hide_index=True, width="stretch")
                show_data(df, key="eia_spot")
    st.divider()
    st.subheader("OilPriceAPI")
    if not xp.key_status()["OilPriceAPI"]:
        st.info("OILPRICEAPI_API_KEY not configured.")
    else:
        codes = st.multiselect("Commodity codes", list(xp.OPA_CODES), default=["WTI_USD", "BRENT_CRUDE_USD"],
                               format_func=lambda c: f"{xp.OPA_CODES[c]} ({c})")
        b1, b2 = st.columns(2)
        if codes and b1.button("Fetch latest quotes"):
            try:
                q = xp.fetch_oilprice_latest(codes)
                st.dataframe(q, hide_index=True, width="stretch")
                if (q["data_status"] != "current").any():
                    st.warning("At least one quote is flagged by the provider as not 'current' — treat it as stale.")
            except ProviderError as exc:
                st.error(str(exc))
        if codes and b2.button("Fetch daily history (paid plan)"):
            got = {}
            for c in codes:
                try:
                    got[c] = xp.fetch_oilprice_history(c, str(start), str(end))
                except ProviderError as exc:
                    st.warning(f"{c}: {exc}")
            if got:
                df = pd.concat([r.data for r in got.values()], axis=1)
                st.plotly_chart(ch.lines(df, "OilPriceAPI daily prices", "USD", crises=False), width="stretch")
                st.dataframe(_meta_table(got.values()), hide_index=True, width="stretch")
                show_data(df, key="opa_hist")

with tabs[2]:
    st.write("Fetch the same symbol from several providers and compare. Differences are expected: Alpha Vantage is unadjusted, "
             "Yahoo is dividend-adjusted, Polygon is split-adjusted, and free plans differ in history length and delay.")
    ks = xp.key_status()
    sym = st.text_input("Ticker", "SPY", max_chars=10).strip().upper()
    a, b_ = st.columns(2)
    s0 = a.date_input("From ", value=(today - pd.Timedelta(days=120)).date(), key="x0")
    s1 = b_.date_input("To ", value=today.date(), key="x1")
    avail = [n for n in ["Yahoo Finance", "Alpha Vantage", "FMP", "Polygon"] if n == "Yahoo Finance" or ks[n]]
    pick = st.multiselect("Providers", avail, default=avail)
    if st.button("Fetch & compare") and sym.isalpha():
        series, metas = {}, []
        for n in pick:
            try:
                if n == "Yahoo Finance":
                    from src.data.market_data import fetch_prices
                    r = fetch_prices([sym], str(s0), str(s1)); ser = r.data[sym]; meta = r.meta
                    ser = ser.rename(n)
                    metas.append(meta.to_dict())
                else:
                    fn = {"Alpha Vantage": lambda: xp.fetch_alphavantage_daily(sym, str(s0), str(s1)),
                          "FMP": lambda: xp.fetch_fmp_eod(sym, str(s0), str(s1)),
                          "Polygon": lambda: xp.fetch_polygon_daily(sym, str(s0), str(s1))}[n]
                    r = fn(); ser = r.data.rename(n); metas.append(r.meta.to_dict())
                series[n] = ser
            except Exception as exc:  # noqa: BLE001
                st.warning(f"{n}: {str(exc)[:220]}")
        if series:
            df = pd.concat(series.values(), axis=1)
            st.plotly_chart(ch.lines(df, f"{sym} close by provider", "USD", crises=False), width="stretch")
            if len(series) > 1:
                common = df.dropna()
                if len(common) > 5:
                    base = common.iloc[:, 0]
                    diff = common.sub(base, axis=0).div(base, axis=0).abs().max().mul(100).round(3)
                    st.markdown(f"**Max absolute difference vs {common.columns[0]} on {len(common)} common days (%)**")
                    st.dataframe(diff.to_frame("max |diff| %"), width="stretch")
                else:
                    st.info("Fewer than 6 overlapping days — cannot compare.")
            st.dataframe(pd.DataFrame(metas)[["source", "identifier", "status", "first_obs", "last_obs", "n_obs", "retrieved_at"]],
                         hide_index=True, width="stretch")
            show_data(df, key="crosscheck")

page_assistant("connectors", None)
profile_footer()
