# Validation & Audit Report

## A. Reproduction benchmark
Running the ported code with `faithful=True` on the notebook's synthetic generator reproduces the notebook's
lead-time table and false-positive rates (enforced by `tests/test_early_warning.py`):

| Stress period | Integrated lead (days) | VaR lead (days) |
|---|---|---|
| Aug 2007 Quant Crisis | 26 | 11 |
| 2008 GFC | none (not flagged) | 8 |
| March 2020 COVID | 21 | 1 |

False-positive rate (notebook definition): integrated 0.493 vs VaR 0.625. Corrected mode: 0.521 vs 0.653, same lead times.

## B. Audit findings
| ID | Finding | Handling |
|---|---|---|
| F1 | Channel 2 used the **forward** 10-day credit change (look-ahead) | corrected mode uses the trailing change |
| F2 | VaR threshold window included day *t* | corrected mode lags by one day |
| F3 | SRI threshold window included day *t* | corrected mode lags by one day |
| F4 | The submitted results come from the notebook's **synthetic fallback**, not empirical data | all such output is labelled SIMULATED; live mode provided |
| F5 | Notebook's FRED OAS/TED requests no longer return 2006–2021 history | documented substitutions (DATA_SOURCES.md) |
| F6 | Cross-currency basis proxy is derived from credit spreads, so channels 2 and 3 are not independent | disclosed; limits the independence claim |
| S1 | Notebook contained hard-coded FRED and EIA API keys | redacted in the repo copy; **keys must be rotated** |

## C. Eight improvements — verdicts computed from the data (SIMULATED data, corrected mode)
| # | Improvement | Verdict | Evidence |
|---|---|---|---|
| 1 | Wrong-way risk under funding deterioration | Demonstrated | corr. diff 0.094, 95% CI [0.033, 0.158] |
| 2 | Identifying correlation breakdowns | Not demonstrated | 0/3 pre-crisis CIs fully above calm baseline |
| 3 | Systemic-risk visibility | Demonstrated | SRI flagged in 3/3 stress windows |
| 4 | Credit–funding feedback loops | Demonstrated | Granger p<0.001 both directions, Bonferroni-significant |
| 5 | Volatility-driven contagion | Demonstrated | vol→corr Granger significant (lag 3) |
| 6 | Extreme credit-loss monitoring | Not demonstrated | OOS pinball loss −5.22% vs market-only |
| 7 | Comprehensive stress assessment | Partially | integrated 2/3 hits vs VaR 3/3; mean lead 23.5 vs 6.7 d |
| 8 | Decision-oriented monitoring | Partially | lower FPR, but higher flag rate and episode false share |

**Interpretation.** On simulated data the integrated system gives earlier warnings in two of three events, but misses the
2008 GFC window and raises more (shorter) episodes. This does **not** establish outperformance on real markets.
**Not tested here:** the live-data path (Yahoo/FRED) could not be reached from the build sandbox; it is covered only by mocked unit tests.
