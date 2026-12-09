"""
Scenario / stress-testing engine — HYPOTHETICAL outputs only.

Method (documented, deterministic):
  1. Start from the latest 60-day covariance Σ = D·R·D of the selected assets
     (the same window the Absorption Ratio uses).
  2. Volatility shock: D ← m_vol·D.
  3. Correlation shock: off-diagonal R ← clip(R + Δρ, −0.99, 0.99), then
     projected to the nearest correlation matrix (eigenvalue clipping) so the
     matrix stays positive semi-definite.
  4. Recompute AR from the shocked Σ; convert to z with the historical AR
     mean/std of the last 252 days (as the model does).
  5. Credit shock Δbp is spread over the 10-day speed window → new widening
     speed → z with the historical speed mean/std → SRI = AR_z·(1+max(cw_z,0)).
  6. Funding shock Δbp is added to the funding spread → funding z → channel 3.
  7. Channel 2 uses the shocked average correlation z and the credit shock z.
  8. Portfolio VaR: Gaussian 99% 1-day VaR of the equal-weight portfolio
     under Σ_shocked (a parametric stress VaR, not the historical benchmark).

Interest-rate shocks are NOT a model input in the estimated framework. They are
accepted only as a documented pass-through to the funding spread when the user
explicitly chooses a pass-through coefficient (default 0), and flagged as an
assumption.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ..models.pca_risk import n_components
from ..utils.config import DEFAULT_PARAMS, ModelParams


@dataclass
class Shock:
    vol_multiplier: float = 1.0
    corr_shift: float = 0.0
    credit_bp: float = 0.0
    funding_bp: float = 0.0
    rates_bp: float = 0.0
    rates_to_funding_passthrough: float = 0.0


def nearest_correlation(R: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh((R + R.T) / 2)
    w = np.clip(w, 1e-6, None)
    A = v @ np.diag(w) @ v.T
    d = np.sqrt(np.diag(A))
    A = A / np.outer(d, d)
    np.fill_diagonal(A, 1.0)
    return A


def _ar_from_cov(S: np.ndarray, frac: float) -> float:
    w = np.clip(np.linalg.eigvalsh(S)[::-1], 0, None)
    return float(w[: n_components(len(w), frac)].sum() / w.sum())


def run_scenario(df: pd.DataFrame, asset_cols: list[str], sri: pd.DataFrame, signal_df: pd.DataFrame,
                 shock: Shock, p: ModelParams = DEFAULT_PARAMS) -> dict:
    rets = df[asset_cols].iloc[-p.ar_window:]
    S = np.cov(rets.values, rowvar=False)
    sd = np.sqrt(np.diag(S))
    R = S / np.outer(sd, sd)
    iu = np.triu_indices(len(sd), 1)

    R_s = R.copy()
    if shock.corr_shift:
        R_s[iu] = np.clip(R[iu] + shock.corr_shift, -0.99, 0.99)
        R_s.T[iu] = R_s[iu]
        R_s = nearest_correlation(R_s)
    sd_s = sd * shock.vol_multiplier
    S_s = R_s * np.outer(sd_s, sd_s)

    hist_ar = sri["AR"].dropna().iloc[-p.z_window:]
    ar_base, ar_s = _ar_from_cov(S, p.n_components_frac), _ar_from_cov(S_s, p.n_components_frac)
    ar_z_s = (ar_s - hist_ar.mean()) / hist_ar.std()

    hist_cw = sri["credit_widening_speed"].dropna().iloc[-p.z_window:]
    cw_now = sri["credit_widening_speed"].dropna().iloc[-1]
    cw_s = cw_now + (shock.credit_bp / 100.0) / p.credit_speed_window
    cw_z_s = (cw_s - hist_cw.mean()) / hist_cw.std()
    sri_s = ar_z_s * (1 + max(cw_z_s, 0))
    sri_thr = sri["SRI_threshold"].dropna().iloc[-1]

    fund = df["funding_spread"]
    fund_hist = fund.iloc[-p.z_window:]
    funding_add = shock.funding_bp / 100.0 + shock.rates_to_funding_passthrough * shock.rates_bp / 100.0
    fund_s = fund.iloc[-1] + funding_add
    xz_now = signal_df["funding_composite_z"].dropna().iloc[-1] - (fund.iloc[-1] - fund_hist.mean()) / fund_hist.std()
    funding_z_s = (fund_s - fund_hist.mean()) / fund_hist.std() + xz_now

    ac_hist = signal_df["avg_corr"].dropna().iloc[-p.z_window:]
    ac_s = float(R_s[iu].mean())
    corr_z_s = (ac_s - ac_hist.mean()) / ac_hist.std()
    credit_z_now = signal_df["credit_signal_z"].dropna().iloc[-1]
    q_hist = df["quality_spread"].diff(p.credit_loss_horizon).dropna().iloc[-p.z_window:]
    credit_z_s = credit_z_now + (shock.credit_bp / 100.0) / (q_hist.std() or np.nan)

    ch = {"channel_1": bool(sri_s > sri_thr),
          "channel_2": bool(credit_z_s > p.channel2_credit_z and corr_z_s > p.channel2_corr_z),
          "channel_3": bool(funding_z_s > p.funding_z_threshold)}
    n_act = sum(ch.values())
    w = np.full(len(sd), 1 / len(sd))
    z99 = stats.norm.ppf(p.var_conf)
    var_base = float(z99 * np.sqrt(w @ S @ w))
    var_s = float(z99 * np.sqrt(w @ S_s @ w))
    return {
        "label": "SIMULATED SCENARIO — hypothetical, not observed data or a forecast",
        "as_of": str(df.index[-1].date()),
        "baseline": {"AR": ar_base, "avg_corr": float(R[iu].mean()), "SRI": float(sri["SRI"].dropna().iloc[-1]),
                     "funding_spread": float(fund.iloc[-1]), "VaR99_1d_eqw": var_base,
                     "n_channels_active": int(signal_df["n_channels_active"].iloc[-1])},
        "shocked": {"AR": ar_s, "AR_z": float(ar_z_s), "avg_corr": ac_s, "credit_widening_z": float(cw_z_s),
                    "SRI": float(sri_s), "SRI_threshold": float(sri_thr), "funding_spread": float(fund_s),
                    "funding_composite_z": float(funding_z_s), "corr_z": float(corr_z_s),
                    "credit_signal_z": float(credit_z_s), "VaR99_1d_eqw": var_s, **ch,
                    "n_channels_active": n_act, "integrated_warning": n_act >= p.min_channels},
        "assumptions": [
            "Shocks are applied instantaneously to the latest 60-day covariance; no dynamics are simulated.",
            "Correlation shift is uniform across pairs, then projected to the nearest valid correlation matrix.",
            "Credit shock is spread evenly over the 10-day widening-speed window.",
            "Funding composite keeps today's cross-currency-proxy component unchanged.",
            f"Rates shock enters only via the user-set pass-through ({shock.rates_to_funding_passthrough:.2f}) to "
            "funding; the estimated models contain no interest-rate variable.",
            "Portfolio VaR is Gaussian parametric on the shocked covariance (equal weights).",
        ],
    }


PRESETS = {
    "Custom": Shock(),
    "2008-style funding & credit shock": Shock(vol_multiplier=2.5, corr_shift=0.25, credit_bp=250, funding_bp=200),
    "Aug-2007-style quant unwind": Shock(vol_multiplier=1.8, corr_shift=0.20, credit_bp=40, funding_bp=60),
    "COVID-style volatility spike": Shock(vol_multiplier=3.0, corr_shift=0.30, credit_bp=150, funding_bp=80),
    "Correlation breakdown only": Shock(corr_shift=0.35),
}
