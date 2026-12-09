# Research Methodology

1. **Absorption Ratio (AR).** Share of variance in the first ⌈20%·N⌉ principal components of a 60-day return window (Kritzman et al., 2011).
2. **Systemic Risk Indicator.** `SRI = z(AR) · (1 + max(z(credit widening speed), 0))`; z-scores use a 252-day window; flag when SRI exceeds its rolling 90th percentile.
3. **Quantile regression.** Market-return quantiles (τ = 0.90/0.95/0.99) on average pairwise correlation and a credit-loss proxy; out-of-sample pinball loss versus a market-only model.
4. **GARCH(1,1)** per asset by SLSQP MLE; EWMA (λ = 0.94) "DCC-style" correlation; a genuine **DCC(1,1)** by QMLE, optionally with regime-switching (a, b) by funding regime and a likelihood-ratio test.
5. **HAR-RV** (Corsi, 2009) with HAC errors; expanding-window out-of-sample RMSE and QLIKE against a naive benchmark.
6. **Moving-block bootstrap** for average-correlation confidence intervals (pre-crisis vs calm baseline).
7. **Integrated early warning.** Channel 1: SRI flag. Channel 2: credit deterioration × correlation. Channel 3: funding-stress regime. Warning when ≥ 2 channels agree.
8. **Benchmark.** 99% historical VaR (250 d). Evaluation: lead time before three stress windows (Aug 2007, 2008 GFC, March 2020), false-positive rate (notebook definition) plus episode-based statistics.
9. **Backtesting.** Kupiec POF, Christoffersen independence, Basel traffic light.
10. **Cascade.** Lead-lag correlations and Bonferroni-adjusted Granger tests across volatility → correlation → credit → funding.

**Faithful vs corrected.** `faithful=True` reproduces the notebook exactly including look-ahead issues F1–F3
(see `VALIDATION_REPORT.md`). `faithful=False` (default in the app) removes them.
