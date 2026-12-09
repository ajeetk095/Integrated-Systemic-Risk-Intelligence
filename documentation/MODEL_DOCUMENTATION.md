# Model Documentation

| Module | Main functions | Notes |
|---|---|---|
| `models/pca_risk.py` | `absorption_ratio`, `eigen_spectrum`, `static_pca` | notebook-exact AR |
| `models/systemic_risk.py` | `systemic_risk_indicator`, `sensitivity_grid` | `faithful` flag controls threshold lag |
| `models/quantile_regression.py` | `fit_quantile_models`, `incremental_value_test`, `coverage_diagnostics` | statsmodels `quantreg` |
| `models/dcc_garch.py` | `fit_univariate_garch`, `fit_dcc`, `lr_test`, `regime_difference_test` | Nelder-Mead QMLE; ~20 s, run on demand |
| `models/har_rv.py` | `fit_har_rv`, `oos_forecast`, `qlike` | squared daily returns as RV proxy |
| `models/bootstrap_correlation.py` | `block_bootstrap_avg_corr_ci`, `precrisis_table` | seeded |
| `models/var_models.py` | `historical_var`, `kupiec_pof`, `christoffersen`, `basel_zone` | lagged threshold when corrected |
| `analytics/early_warning.py` | `integrated_early_warning_system`, `lead_time_and_false_positive_analysis` | |
| `analytics/scenario_engine.py` | `run_scenario`, `nearest_correlation` | instantaneous shocks, no dynamics |

## Escalation playbook (informational, not a trading rule)
| Channels active | Level | Suggested review action |
|---|---|---|
| 0 | Low | Routine monitoring |
| 1 | Elevated | Check which channel; look for corroboration |
| 2 | High | Review concentration, liquidity and funding exposures |
| 3 | Critical | Escalate to risk committee; run scenario analysis |
