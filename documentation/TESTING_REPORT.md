# Testing Report
Run in the build sandbox on Python 3.13 (pandas 3.0) and Python 3.11 (pandas 2.3), Streamlit 1.68: **all tests passed** (see the final count in the delivery notes).
- Unit: data pipeline (mocked providers), PCA/SRI, quantile regression, DCC/GARCH, HAR-RV, bootstrap, VaR, early warning (incl. notebook-reproduction benchmark and a causality check), scenarios, contact service.
- Integration: Streamlit `AppTest` renders `app.py` and all 12 pages in SIMULATED mode without exceptions, and clicks every button (incl. PDF/Excel export, DCC estimation, sensitivity grid, copilot examples).
**Not tested:** real Yahoo/FRED downloads (network blocked in sandbox), live SMTP/Formspree delivery, live LLM calls, Streamlit Cloud deployment, visual/browser rendering. These are implemented but unverified.

## Connectors (added)
11 mocked tests cover parsing, quota/paywall messages, key scrubbing and no-retry on auth errors. **Not tested:** any call to the real EIA,
OilPriceAPI, Alpha Vantage, FMP or Polygon services — use *Data Connectors → Test configured connections* after adding your keys.

## Known test gaps
- Streamlit versions other than 1.68 (minimum supported is 1.51 per Streamlit's release notes) were not run.
- The live Yahoo/FRED/connector paths are covered by mocks only; the Developer form's send path is covered at the service level, not by a browser.
- Browser rendering/CSS (including the hidden honeypot field) was not visually inspected.

## Interactivity additions
`tests/test_page_assistant.py` (19 tests): ordinal formatting, guide completeness, offline guide answers, assistant present and answering on 11 pages, sidebar Refresh/Clear/Reset, parameter overrides change results and out-of-range values are rejected, Executive simulation run/clear.
Not tested: LLM-backed page answers (no network access to the provider here), live data providers, and rendering in browsers other than headless Chromium.
