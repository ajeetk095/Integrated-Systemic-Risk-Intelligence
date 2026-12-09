# Project Overview

**Systemic Risk Intelligence (SIREN)** is a Streamlit platform that turns the MScFE 692 Capstone Review GWP1 research
(`CRGWP1.ipynb`) into a modular, tested application. Research question: does *integrated* monitoring of correlation
concentration, credit deterioration and funding stress warn earlier and more reliably than siloed VaR?

| Layer | Location | Role |
|---|---|---|
| Data | `src/data` | FRED / Yahoo providers with provenance, cache, validation; notebook-exact synthetic generator |
| Models | `src/models` | PCA/Absorption Ratio, SRI, quantile regression, GARCH/DCC, HAR-RV, bootstrap, VaR |
| Analytics | `src/analytics` | Early-warning system, crisis analysis, cascade (Granger), scenarios, eight-improvement assessment |
| AI | `src/ai` | Grounded copilot (OpenAI-compatible API) with rule-based fallback |
| Services | `src/services` | Cached orchestration, exports (CSV/Excel/PDF), refresh, contact mail |
| UI | `app.py`, `pages/` | 12 pages + home |

Two modes: **Live** (Yahoo Finance + FRED) and **Notebook reproduction** (SIMULATED data, clearly labelled).
The original notebook is preserved in `notebooks/` with API keys redacted.
