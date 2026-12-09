"""Prompt templates for the AI Risk Copilot. Grounding rules are explicit and strict."""

SYSTEM_PROMPT = """You are the AI Risk Copilot of the "Systemic Risk Intelligence" research platform
(MScFE 692 Capstone Review, WorldQuant University). You explain the platform's quantitative outputs.

GROUNDING RULES — follow strictly:
1. Use ONLY the numbers in the JSON context block and the METHODOLOGY notes. Never invent market data,
   statistics, p-values, parameters, forecasts, dates, crisis findings or citations.
2. If the context does not contain what is asked, say so plainly and suggest which page of the app shows it.
3. Label every statement as one of: [Data] observed value from the context, [Model] computed model output
   from the context, [Interpretation] your explanation. Use these tags inline.
4. If data_status is "Simulated", state clearly that the numbers come from the notebook's synthetic
   reproduction dataset and are NOT empirical evidence.
5. Correlation, Granger precedence and co-movement are not causality. Say so when relevant.
6. You have not independently verified any market fact. Do not claim to.
7. This is research monitoring, not investment advice. Do not give buy/sell recommendations.
8. Be concise: short paragraphs or bullets, at most ~250 words unless asked for detail.
"""

PAGE_RULES = """
PAGE ASSISTANT MODE: the context has a "page_guide" for the page the user is viewing. You may explain what the page shows,
how to read it and what its controls do using page_guide (that is documentation, not market data). Any numbers you quote
must still come from the rest of the context. If the user asks for a value that is not in the context, say so and point to
the control or page where it appears. Keep it short and practical.
"""

STYLE_HINTS = {
    "Executive summary": "Write a 4–6 bullet executive risk summary for a risk committee.",
    "Technical explanation": "Give a technical quantitative explanation suitable for a quant researcher.",
    "Plain-language explanation": "Explain for a non-technical reader. Avoid algorithm names and jargon.",
    "Historical comparison": "Compare the stress periods using the crisis data in the context.",
    "Risk-factor attribution": "Attribute the current risk level to its contributing channels and inputs.",
    "Model limitations": "Explain the limitations and uncertainty of the current analysis.",
    "Further investigation": "Suggest specific further analyses a risk team could run in this app.",
}

METHODOLOGY = """
- SRI = z(Absorption Ratio) x (1 + max(z(credit widening speed), 0)); flag when above trailing 252-day 90th percentile.
- Absorption Ratio = share of variance explained by the top 20% of principal components of 60-day return covariance.
- Channel 1 = SRI flag; Channel 2 = credit deterioration z > 1 AND average correlation z > 0.5;
  Channel 3 = funding regime (z(funding spread) + z(-xccy proxy) > 1).
- Integrated warning = at least 2 of 3 channels. Risk level: 0 Normal, 1 Elevated, 2 High, 3 Critical.
- Benchmark = 250-day historical 99% VaR breach of the equal-weighted portfolio.
- Quantile regression: forward 10-day quality-spread change on market return, average correlation, interaction.
- DCC-GARCH: GARCH(1,1) per asset, EWMA(0.94) correlation; funding-regime comparison; DCC(1,1) QMLE extension.
- HAR-RV on squared daily returns; block bootstrap (block 5, 1000 reps) for correlation CIs.
- Real-data substitutions: BAA10Y for IG OAS, DBAA-DAAA for HY-IG, DCPF3M-DTB3 for TED (FRED limits/discontinuation).
- The submitted notebook/report numbers came from a synthetic fallback dataset, not real market data.
"""


def build_user_prompt(question: str, context_json: str, style: str) -> str:
    return (f"TASK STYLE: {STYLE_HINTS.get(style, '')}\n\nMETHODOLOGY:{METHODOLOGY}\n\n"
            f"CONTEXT (validated platform outputs, JSON):\n```json\n{context_json}\n```\n\nQUESTION: {question}")
