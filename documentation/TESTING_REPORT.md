# Testing Report
Run in the build sandbox (Python 3.13): **45 unit tests + 14 page smoke tests passed.**
- Unit: data pipeline (mocked providers), PCA/SRI, quantile regression, DCC/GARCH, HAR-RV, bootstrap, VaR, early warning (incl. notebook-reproduction benchmark and a causality check), scenarios, contact service.
- Integration: Streamlit `AppTest` renders `app.py` and all 11 pages in SIMULATED mode without exceptions.
**Not tested:** real Yahoo/FRED downloads (network blocked in sandbox), live SMTP/Formspree delivery, live LLM calls, Streamlit Cloud deployment, visual/browser rendering. These are implemented but unverified.

## Connectors (added)
11 mocked tests cover parsing, quota/paywall messages, key scrubbing and no-retry on auth errors. **Not tested:** any call to the real EIA,
OilPriceAPI, Alpha Vantage, FMP or Polygon services — use *Data Connectors → Test configured connections* after adding your keys.
