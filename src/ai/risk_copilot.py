"""
AI Risk Copilot: grounded LLM answers with a deterministic fallback.

When no LLM is configured or the provider fails, `fallback_answer` builds an
answer from the same structured context using templates — so the copilot is
always useful and the quantitative platform never depends on the LLM.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..utils.formatting import ordinal
from ..utils.validation import validate_user_question
from .context_builder import to_json
from .page_guides import guide_for, guide_markdown, match_faq
from .llm_client import LLMUnavailable, chat, load_config
from .prompts import PAGE_RULES, SYSTEM_PROMPT, build_user_prompt


@dataclass
class CopilotAnswer:
    text: str
    source: str        # "LLM (<model>)" or "Rule-based fallback"
    grounded_keys: list
    warning: str | None = None


def _lead(x) -> str:
    """Lead time in days; a missing value means the signal did not fire before the event."""
    return "no early flag" if x is None or x != x else f"lead {x:.0f} d"


_ord = ordinal


def _f(x, fmt="{:.3f}"):
    return "n/a" if x is None else fmt.format(x)


def fallback_answer(question: str, ctx: dict) -> str:
    q = question.lower()
    s = ctx.get("current_snapshot", {})
    parts = []
    page_id = ctx.get("page_id")
    if page_id:
        # Page-assistant mode: answer "what is this page / how do I read it" from the page guide.
        faq = match_faq(page_id, question)
        overview = any(k in q for k in ["explain this page", "this page", "how do i read", "how to read", "overview", "what is this",
                                        "how to use", "what can i", "help", "controls", "what does this show", "where should i start",
                                        "what is this project", "about this"])
        if faq or overview or not s:
            body = faq if faq else guide_markdown(page_id)
            if faq and not overview:
                body += f"\n\n_(Page: {guide_for(page_id)['title']}. Ask \"Explain this page\" for a full walkthrough.)_"
            return body + "\n\n_Answered from the page guide (rule-based; no LLM configured or LLM unavailable)._"
    if s.get("data_status") == "Simulated":
        parts.append("> **Note:** these figures come from the notebook's SIMULATED reproduction dataset, not real market data.")

    def snapshot():
        return (f"[Model] As of **{s.get('observation_date')}** the risk classification is **{s.get('risk_classification')}** "
                f"with {s.get('channels_active')} of 3 channels active. The Systemic Risk Indicator is "
                f"{_f(s.get('systemic_risk_indicator'))} vs a threshold of {_f(s.get('systemic_risk_threshold'))} "
                f"({_ord((s.get('systemic_risk_percentile') or 0)*100)} historical percentile).")

    if any(k in q for k in ["contribut", "driv", "attribut", "why is", "factor"]):
        parts.append(snapshot())
        parts.append(f"[Model] SRI decomposition: correlation term {_f(s.get('sri_contribution_correlation'))}, "
                     f"credit amplification {_f(s.get('sri_contribution_credit_amplification'))}.")
        parts.append("[Model] Active channels: " + (", ".join(s.get("contributing_factors") or []) or "none") + ".")
        for k, lab in (("volatility_indicator", "Volatility"), ("correlation_indicator", "Correlation"),
                       ("credit_stress_indicator", "Credit"), ("funding_stress_indicator", "Funding")):
            v = s.get(k) or {}
            pct = v.get("percentile", v.get("funding_percentile"))
            parts.append(f"- [Data] {lab}: {_ord((pct or 0)*100)} percentile")
    elif any(k in q for k in ["funding"]):
        f = s.get("funding_stress_indicator") or {}
        parts.append(f"[Model] Funding composite z = {_f(f.get('funding_composite_z'))}; funding spread at the "
                     f"{_f((f.get('funding_percentile') or 0)*100, '{:.0f}')}th percentile. Channel 3 fires when the composite exceeds 1.")
        rc = ctx.get("funding_regime_comparison")
        if rc:
            parts.append("[Model] Average correlation by funding regime: " + "; ".join(
                f"{k}: {_f(v.get('avg_correlation'))} ({int(v.get('n_days') or 0)} days)" for k, v in rc.items()))
        t = ctx.get("funding_regime_corr_difference_test")
        if t:
            parts.append(f"[Model] Stress − normal correlation difference {_f(t.get('diff_stress_minus_normal'))}, "
                         f"95% block-bootstrap CI [{_f(t.get('ci_low'))}, {_f(t.get('ci_high'))}].")
    elif any(k in q for k in ["earlier", "lead", "warning", "outperform", "var", "compare"]) and "crisis" not in q:
        lt = ctx.get("crisis_lead_times_trading_days", {})
        for k, v in lt.items():
            parts.append(f"- [Model] {k}: integrated {_lead(v.get('integrated_lead_days'))}, VaR {_lead(v.get('traditional_VaR_lead_days'))}")
        fp = ctx.get("false_positive_rates", {})
        parts.append(f"[Model] False-positive rate: integrated {_f(fp.get('integrated_flag'))}, VaR {_f(fp.get('traditional_VaR_flag'))}.")
        parts.append("[Interpretation] Three events give no statistical power; a single early flag counts as a lead, "
                     "and the integrated signal fires much more often than VaR breaches.")
    elif any(k in q for k in ["crisis", "2008", "2007", "covid", "2020", "historical"]):
        lt = ctx.get("crisis_lead_times_trading_days", {})
        boot = ctx.get("bootstrap_precrisis_correlation", {})
        for k in lt:
            b = boot.get(k, {})
            parts.append(f"- **{k}** [Model]: integrated {_lead(lt[k].get('integrated_lead_days'))} vs VaR "
                         f"{_lead(lt[k].get('traditional_VaR_lead_days'))}; pre-crisis avg corr {_f(b.get('observed'))} "
                         f"[{_f(b.get('ci_low'))}, {_f(b.get('ci_high'))}].")
        for cs in ctx.get("crisis_summaries", []):
            parts.append(f"- [Data] {cs['name']}: max cumulative drawdown {_f(cs.get('max_cum_drawdown_in_window'), '{:.1%}')}, "
                         f"SRI peak {_f(cs.get('SRI_peak'))}.")
        if not lt:
            parts.append("No crisis windows fall inside the selected analysis period.")
    elif any(k in q for k in ["limit", "uncertain", "caveat", "weakness"]):
        parts += ["- [Interpretation] Only three crisis events: lead-time and hit-rate comparisons have no statistical power.",
                  "- [Interpretation] The xccy-basis proxy is derived from credit data, so channels 2 and 3 are not independent.",
                  "- [Interpretation] GARCH parameters are estimated on the full sample (in-sample fit).",
                  "- [Interpretation] HAR-RV uses squared daily returns, a noisy realized-variance proxy.",
                  "- [Interpretation] Real-data mode substitutes Moody's and CP–T-bill spreads for ICE OAS and TED.",
                  *[f"- [Model warning] {w}" for w in s.get("model_warnings", [])]]
    elif any(k in q for k in ["improvement", "eight", "8 "]):
        for i in ctx.get("eight_improvements", []):
            parts.append(f"{i['n']}. **{i['title']}** — {i['verdict']}. [Model] {i['evidence']}")
    elif "pca" in q or "absorption" in q or "eigen" in q:
        parts.append(f"[Model] Absorption Ratio = {_f(s.get('absorption_ratio'))}: the share of total variance captured by the "
                     "top 20% of principal components of the last 60 days of returns.")
        parts.append("[Interpretation] A higher ratio means assets move together more, so diversification is weaker and "
                     "shocks spread more easily. The SRI turns this into a z-score and amplifies it when credit spreads widen quickly.")
    elif "dcc" in q or "garch" in q:
        rc = ctx.get("funding_regime_comparison") or {}
        parts.append("[Model] Each asset's volatility is modelled with GARCH(1,1); the standardized residuals feed an "
                     "EWMA(0.94) dynamic correlation. " + "; ".join(
                         f"{k}: avg corr {_f(v.get('avg_correlation'))}, avg cond. vol {_f(v.get('avg_conditional_vol'), '{:.4f}')}"
                         for k, v in rc.items()))
        parts.append("The Systemic Risk Models page also estimates a true DCC(1,1) and a funding-regime DCC with an LR test.")
    else:
        parts.append(snapshot())
        parts.append("[Interpretation] Ask about contributing factors, funding stress, crisis comparisons, lead times, "
                     "the eight improvements, PCA, DCC-GARCH or limitations for a more specific answer.")
    parts.append("\n_Rule-based answer generated from platform outputs (no LLM configured or LLM unavailable)._")
    return "\n\n".join(parts)


def ask(question: str, ctx: dict, style: str = "Executive summary", history: list[dict] | None = None) -> CopilotAnswer:
    question = validate_user_question(question)
    cfg = load_config()
    keys = list(ctx.keys())
    if not cfg.configured:
        return CopilotAnswer(fallback_answer(question, ctx), "Rule-based fallback", keys,
                             "No LLM API key configured — showing a rule-based answer.")
    msgs = [{"role": "system", "content": SYSTEM_PROMPT + (PAGE_RULES if ctx.get("page_id") else "")}]
    for h in (history or [])[-6:]:
        if h.get("role") in ("user", "assistant"):
            msgs.append({"role": h["role"], "content": str(h["content"])[:2000]})
    prompt_q = question
    if ctx.get("page_id"):
        g = guide_for(ctx["page_id"])
        prompt_q = (f"[The user is on the page '{g['title']}'. Use ctx.page_guide to explain what the page shows and how to read "
                    f"it, and the current values in the context where relevant.] {question}")
    msgs.append({"role": "user", "content": build_user_prompt(prompt_q, to_json(ctx), style)})
    try:
        return CopilotAnswer(chat(msgs, cfg), f"LLM ({cfg.model})", keys)
    except LLMUnavailable as exc:
        return CopilotAnswer(fallback_answer(question, ctx), "Rule-based fallback", keys,
                             f"LLM unavailable ({exc}) — showing a rule-based answer.")
