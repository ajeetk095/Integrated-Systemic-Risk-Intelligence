"""
Assessment of the EIGHT improvements of the integrated approach (assignment Step 4).

Each improvement is a hypothesis with a pre-declared, computable test. The
verdict is generated from the numbers — it is never hardcoded — so the same
code can say "Not demonstrated" on real data even though the notebook's
synthetic run said otherwise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEMONSTRATED, PARTIAL, NOT_DEM, INCONCLUSIVE = "Demonstrated", "Partially demonstrated", "Not demonstrated", "Inconclusive"


def _f(x, fmt="{:.3f}"):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)


def evaluate_improvements(r: dict) -> list[dict]:
    """`r` is the results bundle from services.model_service.run_full_analysis."""
    out = []
    ev = r.get("evaluation")
    regime_test = r.get("regime_test") or {}
    boot = r.get("bootstrap_table")
    granger = r.get("granger")
    inc = r.get("qr_incremental") or {}
    lead = r.get("lead_table")
    fpr = r.get("fpr")

    # 1 Wrong-way risk & funding deterioration
    lo, hi, d = regime_test.get("ci_low"), regime_test.get("ci_high"), regime_test.get("diff_stress_minus_normal")
    v = INCONCLUSIVE if lo is None else (DEMONSTRATED if lo > 0 else (NOT_DEM if hi is not None and hi < 0 else PARTIAL))
    out.append(dict(
        n=1, title="Wrong-way risk under funding deterioration",
        problem="Siloed VaR ignores that diversification fails exactly when funding conditions deteriorate.",
        approach="Funding-stress regime (Component C) conditions the DCC correlation; correlation is compared across regimes.",
        evidence=f"Mean correlation difference (stress − normal) = {_f(d)}, 95% block-bootstrap CI [{_f(lo)}, {_f(hi)}].",
        conventional="Historical VaR uses own-asset returns only — no regime or correlation information.",
        limitation="Regime is a threshold classifier on a credit-derived xccy proxy; difference is associative, not causal.",
        verdict=v))

    # 2 Correlation breakdown identification
    v, evid = INCONCLUSIVE, "Bootstrap table unavailable."
    if boot is not None and len(boot) > 1:
        calm = boot.iloc[-1]
        crises = boot.iloc[:-1]
        sep = int((crises["ci_low"] > calm["ci_high"]).sum())
        evid = (f"{sep}/{len(crises)} pre-crisis windows have a bootstrap CI entirely above the calm baseline "
                f"(calm observed {calm['observed']:.3f}, CI [{calm['ci_low']:.3f}, {calm['ci_high']:.3f}]).")
        v = DEMONSTRATED if sep == len(crises) else (PARTIAL if sep > 0 else NOT_DEM)
    out.append(dict(n=2, title="Identification of correlation breakdowns", problem="Static correlation assumptions understate joint losses.",
                    approach="Absorption Ratio + rolling average correlation with block-bootstrap uncertainty.",
                    evidence=evid, conventional="VaR on a single return series has no view of cross-asset dependence.",
                    limitation="Non-overlapping CIs are suggestive, not a formal test; 60-day windows give wide intervals.", verdict=v))

    # 3 Systemic risk visibility
    sri = r.get("sri")
    v, evid = INCONCLUSIVE, "n/a"
    if sri is not None and lead is not None:
        hits = 0
        tot = 0
        for name, (s, e) in r["windows"].items():
            win = sri.loc[s:e]
            if len(win.dropna(subset=["SRI"])):
                tot += 1
                hits += int(win["SRI_flag"].any())
        evid = f"SRI flagged inside {hits}/{tot} stress windows; overall SRI flag rate {sri['SRI_flag'].mean():.1%}."
        v = DEMONSTRATED if tot and hits == tot else (PARTIAL if hits else NOT_DEM)
    out.append(dict(n=3, title="Improved systemic-risk visibility", problem="Risk is reported asset-by-asset, hiding system-wide concentration.",
                    approach="One composite SRI combining eigenvalue concentration with credit widening.",
                    evidence=evid, conventional="Desk-level VaR aggregated by simple sum or fixed correlation.",
                    limitation="Threshold is a rolling 90th percentile, so ~10% of days flag by construction.", verdict=v))

    # 4 Credit–funding feedback loops
    v, evid = INCONCLUSIVE, "Granger tests unavailable."
    if granger is not None and len(granger):
        g = granger.set_index(["from", "to"])
        cf = g.loc[("Credit", "Funding")] if ("Credit", "Funding") in g.index else None
        fc = g.loc[("Funding", "Credit")] if ("Funding", "Credit") in g.index else None
        if cf is not None and fc is not None:
            evid = (f"Funding→Credit p={_f(fc['p_value'])} (lag {fc['best_lag']}), Credit→Funding p={_f(cf['p_value'])} "
                    f"(lag {cf['best_lag']}); Bonferroni-adjusted significance: {bool(fc['significant'])}/{bool(cf['significant'])}.")
            n_sig = int(bool(fc["significant"])) + int(bool(cf["significant"]))
            v = DEMONSTRATED if n_sig == 2 else (PARTIAL if n_sig == 1 else NOT_DEM)
    out.append(dict(n=4, title="Earlier detection of credit–funding feedback loops", problem="Credit and funding are monitored by different desks.",
                    approach="Joint monitoring + bidirectional Granger tests on daily changes.", evidence=evid,
                    conventional="Separate credit and treasury dashboards with no cross-signal.",
                    limitation="Granger precedence ≠ causality; daily changes in spreads are noisy.", verdict=v))

    # 5 Volatility-driven contagion
    v, evid = INCONCLUSIVE, "n/a"
    if granger is not None and len(granger):
        g = granger.set_index(["from", "to"])
        if ("Volatility", "Correlation") in g.index:
            row = g.loc[("Volatility", "Correlation")]
            evid = f"Volatility→Correlation Granger p={_f(row['p_value'])} at lag {row['best_lag']} (significant: {bool(row['significant'])})."
            v = DEMONSTRATED if row["significant"] else NOT_DEM
    out.append(dict(n=5, title="Identification of volatility-driven contagion", problem="Volatility spikes propagate into correlation spikes.",
                    approach="DCC-GARCH conditional volatility/correlation + lead-lag tests.", evidence=evid,
                    conventional="Volatility monitored per asset without cross-asset propagation.",
                    limitation="Rolling 21-day vol and 60-day correlation overlap mechanically, inflating precedence.", verdict=v))

    # 6 Extreme credit losses
    imp = inc.get("pct_improvement_oos")
    v = INCONCLUSIVE if imp is None else (DEMONSTRATED if imp > 1 else (PARTIAL if imp > 0 else NOT_DEM))
    out.append(dict(n=6, title="Monitoring of extreme credit losses", problem="Mean regressions miss the tail of credit losses.",
                    approach="Quantile regression with time-varying correlation and its interaction with market returns.",
                    evidence=f"Out-of-sample pinball-loss change at τ=0.95 vs market-only model: {_f(imp, '{:+.2f}%')} (positive = better).",
                    conventional="OLS / unconditional loss distributions.",
                    limitation="Overlapping 10-day targets; in-sample significance overstates predictive value.", verdict=v))

    # 7 Historical stress assessment (lead time + hits)
    v, evid = INCONCLUSIVE, "n/a"
    if ev is not None and "integrated_flag" in ev.index:
        i, t = ev.loc["integrated_flag"], ev.loc["traditional_VaR_flag"]
        evid = (f"Hits: integrated {int(i['hits'])}/{int(i['crises_evaluated'])}, VaR {int(t['hits'])}/{int(t['crises_evaluated'])}; "
                f"mean lead: integrated {_f(i['mean_lead_days'], '{:.1f}')} d, VaR {_f(t['mean_lead_days'], '{:.1f}')} d.")
        better_hits = i["hits"] >= t["hits"]
        better_lead = (i["mean_lead_days"] or 0) > (t["mean_lead_days"] or 0) if not np.isnan(i["mean_lead_days"]) else False
        v = DEMONSTRATED if better_hits and better_lead and i["hits"] == i["crises_evaluated"] else (
            PARTIAL if better_hits or better_lead else NOT_DEM)
    out.append(dict(n=7, title="More comprehensive historical stress assessment", problem="Backward-looking VaR reacts after losses occur.",
                    approach="Three-channel corroboration evaluated on Aug-2007, GFC and COVID with identical windows.",
                    evidence=evid, conventional="250-day historical 99% VaR breach signal.",
                    limitation="Only three events: no statistical power; lead time counts the FIRST flag even if isolated.", verdict=v))

    # 8 Decision support / false alarms
    v, evid = INCONCLUSIVE, "n/a"
    if ev is not None and "integrated_flag" in ev.index and fpr is not None:
        i, t = ev.loc["integrated_flag"], ev.loc["traditional_VaR_flag"]
        evid = (f"False-positive rate (notebook def.): integrated {_f(fpr.get('integrated_flag'))} vs VaR {_f(fpr.get('traditional_VaR_flag'))}; "
                f"flag rate {i['flag_rate']:.1%} vs {t['flag_rate']:.1%}; false-episode share "
                f"{_f(i['share_false_episodes'])} vs {_f(t['share_false_episodes'])}.")
        lower_fpr = fpr.get("integrated_flag", 1) < fpr.get("traditional_VaR_flag", 0)
        lower_eps = (i["share_false_episodes"] or 1) < (t["share_false_episodes"] or 0)
        v = DEMONSTRATED if lower_fpr and lower_eps else (PARTIAL if lower_fpr or lower_eps else NOT_DEM)
    out.append(dict(n=8, title="Decision-oriented monitoring (fewer, corroborated alarms)",
                    problem="Too many uncorroborated alarms cause alert fatigue.",
                    approach="Two-of-three corroboration rule + Normal/Elevated/High/Critical escalation ladder.",
                    evidence=evid, conventional="Single-model breach alerts.",
                    limitation="Integrated flags fire far more often than VaR breaches, so per-flag FPR and alert volume tell different stories.",
                    verdict=v))
    return out
