import streamlit as st

from src.utils.config import APP_NAME, APP_SHORT, APP_TAGLINE, DISCLAIMER
from src.visualization.page_assistant import page_assistant
from src.visualization.dashboards import page_setup, sidebar
from src.visualization.profile import profile_footer

page_setup("About", "ℹ️")
sidebar()
st.title(f"About {APP_SHORT}")
st.markdown(f"**{APP_NAME} — {APP_TAGLINE}**")
st.markdown("""
### Objective
Investigate whether **integrated** risk monitoring identifies systemic financial stress earlier and more reliably than
**siloed** approaches, particularly when credit–funding spirals interact with volatility shocks and correlation breakdowns.

### Academic context
MScFE 692 Capstone Review, Group Work Project 1 (WorldQuant University). The assignment asks for (1) a PCA-based systemic
risk indicator with credit spreads, quantile regression with time-varying correlation, and DCC-GARCH with funding stress;
(2) validation on the August 2007 quant crisis, the 2008 GFC and March 2020 against traditional VaR; (3) validation with
bootstrap correlation uncertainty and HAR-RV; (4) an assessment of eight improvements.

### Research motivation
Standard risk systems measure market, credit and liquidity risk separately. In 2007, 2008 and 2020 the damage came from
their *interaction*: funding stress forced deleveraging, correlations rose, diversification failed, and credit losses
fed back into funding costs (Brunnermeier and Pedersen, 2009).

### Methodology in one paragraph
Three channels — a correlation-concentration indicator amplified by credit widening, a credit-deterioration × correlation
signal, and a funding-stress regime — vote, and a warning needs at least two. The result is compared with a 99% historical
VaR benchmark under an identical evaluation design, and validated with block-bootstrap correlation intervals, HAR-RV
volatility forecasts, VaR backtests and Granger-precedence tests of the hypothesised cascade.

### What this platform adds to the notebook
Live data with provenance, documented corrections of look-ahead bias, a genuine DCC(1,1) and funding-regime DCC with an
LR test, out-of-sample HAR evaluation, VaR backtesting, an evidence-based assessment of the eight improvements whose
verdicts are computed rather than written, a scenario engine, and a grounded AI copilot.

### Technology stack
Python 3.11 · Streamlit · pandas / NumPy / SciPy · statsmodels · Plotly · yfinance · FRED API/CSV · fpdf2 / openpyxl ·
OpenAI-compatible LLM API (OpenRouter by default) · pytest · GitHub Actions · Streamlit Community Cloud.

### Research limitations
- Three crisis events cannot establish statistical superiority; results are case studies.
- The submitted notebook's results were generated on synthetic data; live-data results may differ materially.
- The cross-currency basis is a credit-derived proxy; credit and funding channels are therefore not independent.
- Real-data credit and funding series are substitutes for the original ICE OAS and TED series.
- GARCH is estimated in-sample; HAR-RV uses squared daily returns rather than intraday realized variance.
""")
st.warning(DISCLAIMER + " No regulatory approval, certification or guaranteed prediction is implied.")

page_assistant("about", None)
profile_footer()
