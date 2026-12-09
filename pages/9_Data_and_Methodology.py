import pandas as pd
import streamlit as st

from src.services.export_service import metadata_block, to_csv_bytes
from src.utils.config import FRED_SERIES, PROJECT_ROOT, TICKER_NAMES
from src.visualization.page_assistant import page_assistant
from src.visualization.dashboards import load_core, page_setup, sidebar, status_banner
from src.visualization.profile import profile_footer

page_setup("Data & Methodology", "📚")
sel = sidebar()
st.title("Data Sources & Methodology")
b = load_core(sel)

tabs = st.tabs(["Data directory", "Data quality", "Audit findings", "Methodology", "References"])
with tabs[0]:
    if b is not None:
        status_banner(b)
        st.markdown("**Series used in this session (with provenance)**")
        meta = pd.DataFrame([m.to_dict() for m in b["dataset"].metas])
        st.dataframe(meta, width="stretch", hide_index=True)
        st.markdown("**Column mapping applied:** " + " · ".join(b["dataset"].notes))
    st.markdown("**Catalogue of supported FRED series**")
    st.dataframe(pd.DataFrame(FRED_SERIES).T, width="stretch")
    st.markdown("**Equity / ETF universe (Yahoo Finance, adjusted close)**")
    st.dataframe(pd.Series(TICKER_NAMES, name="description"), width="stretch")
    st.markdown("""
**Status labels.** *Latest available* = freshly downloaded end-of-day data reaching the present · *Historical* = freshly
downloaded, window ends in the past · *Cached* = served from cache (refresh in the sidebar) · *Simulated* = notebook synthetic
data. Nothing is labelled real-time: Yahoo Finance and FRED publish end-of-day values with a delay.

**Key substitutions (verified December 2026).** FRED now serves only the last three years of ICE BofA OAS data, and TEDRATE
was discontinued on 21 January 2022 with the end of LIBOR. The notebook's 2006–2021 FRED request therefore returns no OAS
history. Live mode uses series with full daily history and the same economic role:
- IG OAS → **BAA10Y** (Moody's Baa − 10Y Treasury)
- HY − IG differential → **DBAA − DAAA** (Moody's Baa − Aaa)
- TED spread → **DCPF3M − DTB3** (90-day AA financial CP − 3M T-bill), or TEDRATE up to 2022 if selected
- Cross-currency basis → notebook proxy (credit-derived); no free daily basis series exists.
""")

with tabs[1]:
    if b is not None:
        st.dataframe(b["dataset"].quality, width="stretch")
        for i in b["dataset"].return_issues:
            st.warning(i)
        m = metadata_block("Data quality report", f"{sel.start} to {sel.end}", list(b["dataset"].df.columns),
                           b["dataset"].source_label, b["dataset"].status.value, "src/data/data_validation.py")
        st.download_button("Export data-quality report (CSV)", to_csv_bytes(b["dataset"].quality, m), "data_quality.csv", "text/csv")

docs = PROJECT_ROOT / "documentation"
with tabs[2]:
    f = docs / "VALIDATION_REPORT.md"
    st.markdown(f.read_text(encoding="utf-8") if f.exists() else "Validation report not found.")
with tabs[3]:
    f = docs / "RESEARCH_METHODOLOGY.md"
    st.markdown(f.read_text(encoding="utf-8") if f.exists() else "Methodology document not found.")
with tabs[4]:
    st.markdown("""
- Adrian, Tobias, and Markus K. Brunnermeier. "CoVaR." *American Economic Review*, vol. 106, no. 7, 2016, pp. 1705–41.
- Basel Committee on Banking Supervision. *Supervisory Framework for the Use of "Backtesting" in Conjunction with the Internal Models Approach to Market Risk Capital Requirements*. Bank for International Settlements, 1996.
- Brunnermeier, Markus K., and Lasse Heje Pedersen. "Market Liquidity and Funding Liquidity." *Review of Financial Studies*, vol. 22, no. 6, 2009, pp. 2201–38.
- Christoffersen, Peter F. "Evaluating Interval Forecasts." *International Economic Review*, vol. 39, no. 4, 1998, pp. 841–62.
- Corsi, Fulvio. "A Simple Approximate Long-Memory Model of Realized Volatility." *Journal of Financial Econometrics*, vol. 7, no. 2, 2009, pp. 174–96.
- Engle, Robert. "Dynamic Conditional Correlation." *Journal of Business & Economic Statistics*, vol. 20, no. 3, 2002, pp. 339–50.
- Khandani, Amir E., and Andrew W. Lo. "What Happened to the Quants in August 2007?" *Journal of Investment Management*, vol. 5, no. 4, 2007, pp. 5–54.
- Koenker, Roger, and Gilbert Bassett Jr. "Regression Quantiles." *Econometrica*, vol. 46, no. 1, 1978, pp. 33–50.
- Kritzman, Mark, et al. "Principal Components as a Measure of Systemic Risk." *Journal of Portfolio Management*, vol. 37, no. 4, 2011, pp. 112–26.
- Kupiec, Paul H. "Techniques for Verifying the Accuracy of Risk Measurement Models." *Journal of Derivatives*, vol. 3, no. 2, 1995, pp. 73–84.
- Künsch, Hans R. "The Jackknife and the Bootstrap for General Stationary Observations." *Annals of Statistics*, vol. 17, no. 3, 1989, pp. 1217–41.
- Federal Reserve Bank of St. Louis. *FRED, Federal Reserve Economic Data*. fred.stlouisfed.org.

References above are the methodological sources of the implemented models (MLA style).
""")

page_assistant("data", None)
profile_footer()
