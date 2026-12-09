"""
Systemic Risk Intelligence — AI-Integrated Early Warning Platform
Entry point for Streamlit (`streamlit run app.py`). Pages live in /pages.
"""
import streamlit as st

from src.utils.config import APP_NAME, APP_SHORT, APP_TAGLINE, DISCLAIMER
from src.visualization.page_assistant import page_assistant
from src.visualization.dashboards import card, page_setup, sidebar
from src.visualization.profile import profile_footer

page_setup("Home", "📡")
sel = sidebar()

st.markdown("<div class='small-muted'>MScFE 692 · Capstone Review · Group Work Project 1</div>", unsafe_allow_html=True)
st.title(f"{APP_SHORT} — {APP_NAME}")
st.markdown(f"#### {APP_TAGLINE}")
st.write(
    "Does integrated monitoring of **credit, funding, volatility and correlation** warn of systemic stress earlier than "
    "siloed risk models — especially when credit–funding spirals coincide with correlation breakdowns? "
    "This platform turns the group's research notebook into a live, testable monitoring system: every number on every "
    "page is computed from downloaded data (or, when you choose it explicitly, from the notebook's simulated dataset)."
)

c = st.columns(4)
c[0].markdown(card("Mandatory components", "3", "PCA-SRI · Quantile regression · DCC-GARCH"), unsafe_allow_html=True)
c[1].markdown(card("Crises validated", "3", "Aug 2007 · GFC 2008 · COVID 2020"), unsafe_allow_html=True)
c[2].markdown(card("Validation tools", "2 + VaR", "Block bootstrap · HAR-RV · Kupiec/Christoffersen"), unsafe_allow_html=True)
c[3].markdown(card("Current data mode", "Simulated" if "SIMULATED" in sel.mode else "Live", sel.start + " → " + sel.end),
              unsafe_allow_html=True)

st.subheader("Navigate")
pages = [
    ("pages/1_Executive_Dashboard.py", "Executive Dashboard", "Current systemic risk level, sub-indicators and warnings."),
    ("pages/2_Live_Risk_Monitoring.py", "Live Risk Monitoring", "Volatility, spreads, correlations, eigenvalues, regimes."),
    ("pages/3_Systemic_Risk_Models.py", "Systemic Risk Models", "PCA-SRI, quantile regression, DCC-GARCH, HAR-RV, bootstrap."),
    ("pages/4_Historical_Crisis_Analysis.py", "Historical Crisis Analysis", "2007, 2008, 2020: lead times vs VaR."),
    ("pages/5_Risk_Cascade_Intelligence.py", "Risk Cascade Intelligence", "How stress propagates — tested, not assumed."),
    ("pages/6_Scenario_Analysis.py", "Scenario Analysis", "Hypothetical shocks through the documented model chain."),
    ("pages/7_Model_Diagnostics.py", "Model Diagnostics", "Residuals, backtests, forecast errors, the 8 improvements."),
    ("pages/8_AI_Risk_Copilot.py", "AI Risk Copilot", "Grounded explanations of the platform's own outputs."),
    ("pages/9_Data_and_Methodology.py", "Data & Methodology", "Sources, quality report, audit findings, references."),
    ("pages/10_About.py", "About", "Project context, stack, limitations, disclaimer."),
    ("pages/12_Data_Connectors.py", "Data Connectors", "EIA, OilPriceAPI, Alpha Vantage, FMP, Polygon — enabled by your keys."),
    ("pages/11_Developer.py", "Developer", "About the developer and contact form."),
]
cols = st.columns(3)
for i, (path, name, desc) in enumerate(pages):
    with cols[i % 3]:
        st.page_link(path, label=f"**{name}**")
        st.caption(desc)

st.divider()
st.markdown(
    "**Important transparency note.** The submitted notebook's FRED download returned no rows, so every result in the "
    "notebook and report was produced by its synthetic fallback. Select **Notebook reproduction (SIMULATED data)** in the "
    "sidebar to reproduce those numbers exactly; select **Live data** to run the same models on real Yahoo Finance and FRED "
    "data. See *Data & Methodology → Audit findings*."
)
st.caption(DISCLAIMER)

page_assistant("home", None)
profile_footer()
