"""
HAR-RV (Corsi, 2009) — Step 3(b) validation.

Notebook-exact (cell 27): RV_t = r_t² (squared daily return as realized-
variance proxy — no intraday data is available), regressed by OLS on
RV_d (t−1), RV_w (mean t−5..t−1), RV_m (mean t−22..t−1).
Persistence = β_d + β_w + β_m.

Extensions: expanding-window out-of-sample one-step forecasts, compared with
a naive RV_m benchmark using RMSE and QLIKE, overall and on high-volatility
days; HAC (Newey-West) standard errors; Ljung-Box on residuals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox


def har_rv_components(ret: pd.Series) -> pd.DataFrame:
    rv = ret ** 2
    return pd.DataFrame({"RV": rv, "RV_d": rv.shift(1), "RV_w": rv.shift(1).rolling(5).mean(),
                         "RV_m": rv.shift(1).rolling(22).mean()}).dropna()


def fit_har_rv(ret: pd.Series):
    data = har_rv_components(ret)
    X = sm.add_constant(data[["RV_d", "RV_w", "RV_m"]])
    model = sm.OLS(data["RV"], X).fit()
    persistence = model.params[["RV_d", "RV_w", "RV_m"]].sum()
    return model, float(persistence), data


def har_hac(data: pd.DataFrame, lags: int = 22):
    X = sm.add_constant(data[["RV_d", "RV_w", "RV_m"]])
    return sm.OLS(data["RV"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def qlike(rv: np.ndarray, f: np.ndarray) -> float:
    f = np.maximum(f, 1e-12)
    rv = np.maximum(rv, 1e-12)
    return float(np.mean(rv / f - np.log(rv / f) - 1))


def oos_forecast(ret: pd.Series, train_frac: float = 0.7, refit_every: int = 21) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window OOS forecasts; refit every `refit_every` days to keep it fast."""
    data = har_rv_components(ret)
    X = sm.add_constant(data[["RV_d", "RV_w", "RV_m"]]).values
    y = data["RV"].values
    split = int(len(data) * train_frac)
    preds = np.full(len(data), np.nan)
    beta = None
    for t in range(split, len(data)):
        if beta is None or (t - split) % refit_every == 0:
            beta = np.linalg.lstsq(X[:t], y[:t], rcond=None)[0]
        preds[t] = X[t] @ beta
    out = pd.DataFrame({"RV": y, "HAR_forecast": preds, "naive_RV_m": data["RV_m"].values}, index=data.index).iloc[split:]
    out["HAR_forecast_floored"] = out["HAR_forecast"].clip(lower=1e-10)
    hi = out["RV"] > out["RV"].quantile(0.9)
    rows = []
    for lab, m in (("All OOS days", slice(None)), ("High-vol days (top 10% RV)", hi)):
        sub = out.loc[m]
        for name, col in (("HAR-RV", "HAR_forecast_floored"), ("Naive RV_m", "naive_RV_m")):
            rows.append({"sample": lab, "model": name,
                         "RMSE": float(np.sqrt(np.mean((sub["RV"] - sub[col]) ** 2))),
                         "QLIKE": qlike(sub["RV"].values, sub[col].values), "n": int(len(sub))})
    return out, pd.DataFrame(rows)


def residual_diagnostics(model) -> pd.DataFrame:
    lb = acorr_ljungbox(model.resid, lags=[5, 10, 22], return_df=True)
    lb.index.name = "lag"
    return lb
