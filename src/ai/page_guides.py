"""
Plain-language guides for every page. They feed the per-page assistant: the rule-based fallback answers from
them directly, and the LLM receives the same text as grounding context. Guides describe what a page shows and how
to read it — current numbers always come from the computed context, never from these texts.
"""
from __future__ import annotations

PAGE_GUIDES: dict[str, dict] = {
    "home": {
        "title": "Home",
        "purpose": "Entry point: states the research question (does integrated monitoring of credit, funding, volatility and "
                   "correlation warn earlier than siloed models?) and links to every page.",
        "how_to_read": ["The four cards summarise the project scope and the data mode currently selected in the sidebar.",
                        "Use the page links to move between the dashboard, models, crisis validation, cascade, scenarios, "
                        "diagnostics, AI copilot, data/methodology, About and Developer pages."],
        "controls": ["Sidebar: data source (live or simulated), dates, asset group, funding series, notebook-faithful toggle, "
                     "model parameters, and the Refresh / Clear / Reset buttons."],
        "caveats": ["Simulated mode reproduces the submitted notebook and is not evidence about real markets."],
        "faq": [],
        "examples": ["What is this project about?", "Where should I start?", "What is simulated mode?"],
    },
    "exec": {
        "title": "Executive Risk Dashboard",
        "purpose": "One-screen summary of current systemic stress: the Systemic Risk Indicator (SRI), how many of the three "
                   "channels are active, and the overall risk level (Normal / Elevated / High / Critical).",
        "how_to_read": [
            "Top cards: SRI (with its rolling threshold and historical percentile), channels active out of 3, credit spread, "
            "funding stress (z-score), 21-day annualised volatility, and 60-day average pairwise correlation.",
            "Gauges: each shows the point-in-time percentile of an indicator versus its own history up to that date — "
            "0 is the calmest it has been, 100 the most stressed. Colour moves green → amber → orange → red at the 50th, 80th "
            "and 95th percentile.",
            "SRI chart: blue line is the SRI, dotted line its flag threshold, red dots days above the threshold; red shading "
            "marks the three stress windows. Drag the slider under the chart or use Quick range to zoom.",
            "Risk timeline: colour = risk level for each day (weekly maximum when many years are shown). 2 or more active channels "
            "= integrated warning.",
            "Attribution chart: splits the SRI into a correlation term and a credit-amplification term that add up exactly."],
        "controls": ["Quick range and Display window, chart options (flags, shading, timeline resolution), the What-if simulation "
                     "panel, and the sidebar parameters."],
        "caveats": ["Percentiles are point-in-time, so they use no future data.",
                    "On simulated data the numbers are not empirical market evidence.",
                    "Guidance is for monitoring, not an investment recommendation."],
        "faq": [
            {"keywords": ["gauge", "percentile", "pct"], "answer":
                "Each gauge shows where today's reading sits in the distribution of that indicator's own history up to today. "
                "The 83rd percentile means 83% of past days were calmer. It is a relative ranking, not a probability of a crisis."},
            {"keywords": ["channel"], "answer":
                "There are three channels: (1) correlation × credit — the SRI is above its rolling threshold; (2) credit "
                "deterioration together with correlation convergence; (3) a funding-stress regime. Two or more active channels "
                "form the integrated warning."},
            {"keywords": ["sri", "indicator", "threshold"], "answer":
                "SRI = z(absorption ratio) × (1 + max(z(credit widening speed), 0)). The absorption ratio measures how much of the "
                "variance a few principal components explain; when assets move together it rises. Credit widening amplifies it. "
                "It is flagged when it exceeds its rolling percentile threshold (default 90th, adjustable in the sidebar)."},
            {"keywords": ["level", "normal", "elevated", "critical", "high"], "answer":
                "Risk level is set by how many channels are active: 0 Normal, 1 Elevated, 2 High, 3 Critical."},
            {"keywords": ["what-if", "what if", "simulat", "shock"], "answer":
                "The What-if panel applies a hypothetical shock (volatility multiplier, correlation shift, credit and funding "
                "widening) to today's state and shows the resulting channels and risk level next to the baseline. It is a "
                "simulation, not a forecast."}],
        "examples": ["Explain this page", "How do I read the gauges?", "What are the three channels?",
                     "Why is the risk level what it is?"],
    },
    "live": {
        "title": "Live Risk Monitoring",
        "purpose": "Watch the individual indicators behind the dashboard over time: volatility, credit and funding spreads, "
                   "correlation structure, PCA eigenvalues, and systemic-risk regimes.",
        "how_to_read": [
            "Volatility tab: rolling realised volatility of the equal-weighted portfolio and of individual assets.",
            "Credit & funding tab: credit spread, quality spread, funding spread and the cross-currency-basis proxy in their own units.",
            "Correlation tab: average pairwise correlation over time, and a correlation matrix for the date you pick with the slider.",
            "PCA tab: eigenvalue spectrum — a dominant first component means assets are moving as one block.",
            "Systemic risk tab: SRI with regimes. Optional live FRED series can be fetched on demand."],
        "controls": ["Quick range and Display window; the 'Correlation matrix as of' slider; asset group and dates in the sidebar."],
        "caveats": ["Needs at least ~60 trading days in the window for the correlation matrix.",
                    "Data status (live, historical, cached, simulated) is shown in the banner above."],
        "faq": [{"keywords": ["eigen", "pca", "component"], "answer":
                 "The eigenvalue spectrum shows how much variance each principal component explains. If the first one grows, "
                 "diversification is shrinking because assets share one common driver."}],
        "examples": ["Explain this page", "What does the correlation matrix show?", "What is the PCA tab for?"],
    },
    "models": {
        "title": "Integrated Systemic Risk Model",
        "purpose": "The three mandatory components of the assignment plus validation tools, each in its own tab.",
        "how_to_read": [
            "Component A — PCA/SRI: absorption ratio, SRI and flags; a sensitivity grid shows how robust the flags are to the "
            "window and threshold choices (runs on demand).",
            "Component B — quantile regression: tail quantiles of market returns explained by correlation and a credit-loss proxy, "
            "with an out-of-sample pinball-loss comparison against a market-only model.",
            "Component C — GARCH / EWMA correlation by funding regime, with a regime-difference test; a true DCC(1,1) can be "
            "estimated on demand (it takes about 20 seconds).",
            "HAR-RV and bootstrap: volatility forecasting accuracy, and block-bootstrap confidence intervals for average correlation."],
        "controls": ["Buttons to run the sensitivity grid, DCC estimation and rolling bootstrap band; sidebar parameters change "
                     "the underlying windows and thresholds."],
        "caveats": ["GARCH/DCC are estimated in-sample on the full sample.",
                    "HAR-RV uses squared daily returns as a realised-variance proxy.",
                    "Heavy estimations run only when you click, to keep the page responsive."],
        "faq": [{"keywords": ["pinball", "quantile"], "answer":
                 "Pinball loss scores a quantile forecast: it penalises misses on the side the quantile cares about more. Lower is "
                 "better. The page compares a model with the stress variables against one without, out of sample."},
                {"keywords": ["bootstrap", "interval", "ci"], "answer":
                 "The moving-block bootstrap resamples blocks of returns to keep short-term dependence, giving a confidence interval "
                 "for the average pairwise correlation. Non-overlapping intervals suggest a real difference."}],
        "examples": ["Explain this page", "What is the pinball loss?", "What does the bootstrap interval mean?"],
    },
    "crisis": {
        "title": "Historical Crisis Analysis",
        "purpose": "Tests the integrated early-warning system against the August 2007 quant crisis, the 2008 GFC and March 2020, "
                   "and compares it with a traditional 99% VaR benchmark.",
        "how_to_read": [
            "Lead time = trading days between the first warning in the look-back window and the start of the stress window; "
            "larger is earlier. 'No early flag' means the signal did not fire in the look-back period.",
            "False-positive rate: share of flagged days not followed by a drawdown, for the integrated system versus VaR.",
            "Crisis deep-dive: pick an event to see prices, SRI, correlation and channels around it.",
            "Comparison table: the three events side by side."],
        "controls": ["Event selector, sensitivity expander, and sidebar parameters (channels required, thresholds)."],
        "caveats": ["Three events give almost no statistical power; this is a case study, not proof.",
                    "The integrated signal fires far more often than VaR breaches, so more false alarms are expected.",
                    "Corrected mode removes look-ahead issues; notebook-faithful mode reproduces the original numbers."],
        "faq": [{"keywords": ["lead", "early"], "answer":
                 "Lead time counts the trading days before a stress window that the signal first fired. The page puts the integrated "
                 "system and VaR side by side so you can see which warned first."},
                {"keywords": ["false", "positive"], "answer":
                 "A false positive is a flagged day not followed by a large drawdown within the look-ahead window. A lower rate is "
                 "better, but it must be read together with how often each signal fires."}],
        "examples": ["Explain this page", "What is a lead time?", "Did the integrated model beat VaR?"],
    },
    "cascade": {
        "title": "Risk Cascade Intelligence",
        "purpose": "Tests whether stress propagates in a sequence — volatility → correlation → credit → funding — using lead-lag "
                   "correlations and Granger causality.",
        "how_to_read": [
            "Network: arrows show statistically significant Granger precedence between risk factors (after Bonferroni correction).",
            "Event sequence: which factor moved first around each stress window.",
            "Heatmap: cross-correlations at different lags; the peak lag shows which series leads.",
            "Lead-lag tab: the strongest lag per pair."],
        "controls": ["Maximum lag selector; sidebar asset and date choices."],
        "caveats": ["Granger causality means predictive precedence, not true cause and effect.",
                    "Results depend on the lag length and sample window."],
        "faq": [{"keywords": ["granger"], "answer":
                 "Granger causality asks whether past values of one series improve forecasts of another beyond the other's own "
                 "past. It shows predictive precedence, not causation."}],
        "examples": ["Explain this page", "What is Granger causality?", "What does the network show?"],
    },
    "scenario": {
        "title": "Scenario Analysis & Stress Testing",
        "purpose": "Apply a hypothetical shock to the latest market state and see how the indicators, channels and risk level respond.",
        "how_to_read": [
            "Choose a preset or set the sliders (volatility, correlation, credit and funding shocks).",
            "Results compare baseline versus shocked values and show which channels switch on.",
            "Assumptions list exactly what was shocked and how the correlation matrix was repaired to stay valid."],
        "controls": ["Preset selector, shock sliders, CSV export of the result."],
        "caveats": ["Shocks are instantaneous and static: no dynamics, no second-round effects.",
                    "Every result is labelled as a simulated scenario, not a forecast."],
        "faq": [{"keywords": ["nearest", "positive", "valid", "matrix"], "answer":
                 "After shocking correlations the matrix may stop being a valid correlation matrix, so it is projected to the "
                 "nearest valid one (symmetric, unit diagonal, positive semi-definite)."}],
        "examples": ["Explain this page", "What does a preset do?", "Why is the correlation matrix adjusted?"],
    },
    "diagnostics": {
        "title": "Model Diagnostics & Validation",
        "purpose": "Evidence behind the model: the eight improvements assessed against the data, parameters, data quality, GARCH "
                   "residual tests, VaR backtests, HAR-RV accuracy, and downloadable reports.",
        "how_to_read": [
            "Eight improvements: each has a verdict (Demonstrated / Partially / Not demonstrated) computed from the numbers, "
            "with the evidence, the conventional-model comparison and the limitation.",
            "VaR backtest: Kupiec (breach frequency), Christoffersen (independence) and the Basel traffic-light zone.",
            "HAR-RV accuracy: out-of-sample RMSE and QLIKE versus a naive benchmark.",
            "Export: build Excel or PDF with the metadata block (data status, parameters, limitations)."],
        "controls": ["Tabs, the 'Build export files' button, sidebar parameters."],
        "caveats": ["Verdicts describe the selected data; on simulated data they are not evidence about real markets.",
                    "Tiny negative likelihood-ratio statistics can appear because the optimiser is not exactly nested-optimal."],
        "faq": [{"keywords": ["kupiec", "christoffersen", "basel", "traffic"], "answer":
                 "Kupiec tests whether the share of VaR breaches matches the expected rate; Christoffersen tests whether breaches "
                 "cluster; the Basel traffic light classifies the last 250 days as Green, Yellow or Red by breach count."},
                {"keywords": ["qlike", "rmse"], "answer":
                 "RMSE and QLIKE both score volatility forecasts (lower is better). QLIKE penalises under-prediction of variance "
                 "more, which matters for risk."}],
        "examples": ["Explain this page", "What do the verdicts mean?", "What is the Basel traffic light?"],
    },
    "data": {
        "title": "Data Sources & Methodology",
        "purpose": "Where every number comes from, how clean it is, what was audited and corrected, how each method works, and "
                   "the academic references.",
        "how_to_read": [
            "Data directory: each series with source, status (latest, historical, cached, simulated) and observation range.",
            "Data quality: missing values, duplicates and outliers per series.",
            "Audit findings: the issues found in the original notebook (look-ahead bias, synthetic data, substitutions).",
            "Methodology and references."],
        "controls": ["Tabs and the data-quality CSV export."],
        "caveats": ["FRED no longer serves long ICE OAS history and TEDRATE ended in 2022, so documented substitutes are used."],
        "faq": [{"keywords": ["substitut", "oas", "ted"], "answer":
                 "Baa−10Y replaces IG OAS, Baa−Aaa replaces the HY−IG differential, and CP−T-bill replaces the TED spread because the "
                 "original series are unavailable or discontinued on FRED. The cross-currency basis stays a credit-derived proxy."}],
        "examples": ["Explain this page", "Why are there substitute series?", "What was found in the audit?"],
    },
    "about": {
        "title": "About",
        "purpose": "Project objective, academic context, methodology in brief, technology stack, and research limitations.",
        "how_to_read": ["Read top to bottom; the limitations list is the most important section for interpreting results."],
        "controls": [],
        "caveats": ["Research and educational tool; not investment advice and not a regulatory model."],
        "faq": [], "examples": ["Explain this page", "What are the main limitations?", "What technologies are used?"],
    },
    "developer": {
        "title": "Developer",
        "purpose": "Short bio of the developer and a contact form that delivers messages by email.",
        "how_to_read": ["Fill in name, email, subject and message, tick consent, and send. A 60-second cooldown and a hidden "
                        "anti-spam field protect the form."],
        "controls": ["The contact form."],
        "caveats": ["If mail delivery is not configured on this deployment the form says so and stays disabled."],
        "faq": [{"keywords": ["send", "email", "mail", "contact", "not work", "disabled"], "answer":
                 "The form works only when the app owner has configured SMTP or Formspree in the secrets. If the button is disabled, "
                 "mail is not configured on this deployment."}],
        "examples": ["Explain this page", "Why is the send button disabled?"],
    },
    "connectors": {
        "title": "Data Connectors",
        "purpose": "Optional providers (EIA, OilPriceAPI, Alpha Vantage, FMP, Polygon) that switch on when their API key is present.",
        "how_to_read": [
            "Connection status: which keys are configured (never the key itself) and a test button that makes one small request each.",
            "Energy & oil: EIA daily spot prices (official, delayed) and OilPriceAPI quotes/history (history needs a paid plan).",
            "Equity cross-check: the same ticker from several providers, with the maximum difference between them."],
        "controls": ["Date inputs, provider selectors and fetch buttons."],
        "caveats": ["These feeds are for monitoring and cross-checking; they are not inputs to the risk models.",
                    "Providers differ in adjustment (Alpha Vantage unadjusted, Yahoo dividend-adjusted) so small differences are normal."],
        "faq": [], "examples": ["Explain this page", "Why is a provider not configured?", "Why do prices differ between providers?"],
    },
}


def guide_for(page_id: str) -> dict:
    return PAGE_GUIDES.get(page_id, PAGE_GUIDES["home"])


def guide_markdown(page_id: str) -> str:
    g = guide_for(page_id)
    out = [f"**{g['title']}** — {g['purpose']}", "", "**How to read it**"] + [f"- {x}" for x in g["how_to_read"]]
    if g["controls"]:
        out += ["", "**What you can control**"] + [f"- {x}" for x in g["controls"]]
    if g["caveats"]:
        out += ["", "**Keep in mind**"] + [f"- {x}" for x in g["caveats"]]
    return "\n".join(out)


def match_faq(page_id: str, question: str) -> str | None:
    q = question.lower()
    for item in guide_for(page_id)["faq"]:
        if any(k in q for k in item["keywords"]):
            return item["answer"]
    return None
