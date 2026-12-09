# Systemic Risk Intelligence (SIREN)

Integrated systemic-risk monitoring built from the MScFE 692 Capstone Review GWP1 research: PCA Absorption Ratio + credit
amplification, quantile regression, GARCH/DCC with funding regimes, HAR-RV, block bootstrap, VaR backtesting, a three-channel
early-warning system, cascade analysis, scenarios and a grounded AI copilot.

> **Transparency.** Simulated data is always labelled SIMULATED. The submitted notebook's numbers came from its synthetic
> fallback and are **not** evidence about real markets. Nothing here is investment advice.

## 1. Features
11-page Streamlit app · live Yahoo/FRED data with provenance · notebook reproduction mode · corrected (no look-ahead) mode ·
eight-improvement assessment with computed verdicts · scenario engine · CSV/Excel/PDF exports · AI copilot · developer contact form.

## 2. Pages
Home · Data Connectors · Executive Dashboard · Live Risk Monitoring · Systemic Risk Models · Historical Crisis Analysis · Risk Cascade ·
Scenario Analysis · Model Diagnostics · AI Risk Copilot · Data & Methodology · About · Developer.

## 3. Architecture
`src/{data,models,analytics,ai,visualization,services,utils}` + `pages/`. See `documentation/PROJECT_OVERVIEW.md`.

## 4. Quick start
```bash
pip install -r requirements.txt
streamlit run app.py
```
Choose **Notebook reproduction (SIMULATED)** in the sidebar to run without internet.

## 5. Configuration
Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (git-ignored). Every key is optional.

## 6. Data
See `documentation/DATA_SOURCES.md` (including substitutions for ICE OAS and TED).

## 7. Methodology
See `documentation/RESEARCH_METHODOLOGY.md`, `MODEL_DOCUMENTATION.md`.

## 8. Validation
See `documentation/VALIDATION_REPORT.md` (audit findings F1–F6, benchmark, eight verdicts).

## 9. Testing
`PYTHONPATH=. pytest -q` — unit, page-render and click-through tests; providers mocked. See `TESTING_REPORT.md` for what is *not* tested.

## 10. AI Copilot
OpenAI-compatible API (OpenRouter default); rule-based fallback without a key. See `AI_ARCHITECTURE.md`.

## 11. Contact form
Developer page → SMTP or Formspree via secrets; honeypot, cooldown, validation.

## 12. Deployment
Streamlit Community Cloud steps in `documentation/DEPLOYMENT.md`.

## 13. Security
See `documentation/SECURITY.md`. **Rotate the FRED/EIA keys that were hard-coded in the original notebook.**

## 14. Limitations
See `documentation/LIMITATIONS.md`.

## 15. Author & license
Ajeet Kumar — MIT License. Academic basis: MScFE 692, WorldQuant University. Original notebook preserved (keys redacted) in `notebooks/`.
