"""Includes the notebook reproduction benchmark: faithful mode on the notebook's
synthetic data must reproduce the lead-time table and false-positive rates."""
import numpy as np

from src.analytics.early_warning import integrated_early_warning_system, lead_time_and_false_positive_analysis
from src.services import model_service as ms
from src.utils.config import EQUITY_TICKERS, NOTEBOOK_PARAMS, STRESS_WINDOWS


def test_notebook_reproduction_benchmark():
    b = ms.core_results(ms.MODE_SIM, tuple(EQUITY_TICKERS), "2006-01-01", "2021-06-30", "cp_bill", True)
    lt, fpr = b["lead_table"], b["fpr"]
    assert lt.loc["Aug 2007 Quant Crisis", "integrated_lead_days"] == 26
    assert np.isnan(lt.loc["2008 GFC", "integrated_lead_days"])
    assert lt.loc["March 2020 COVID", "integrated_lead_days"] == 21
    assert list(lt["traditional_VaR_lead_days"]) == [11, 8, 1]
    assert round(fpr["integrated_flag"], 3) == 0.493 and round(fpr["traditional_VaR_flag"], 3) == 0.625


def test_signal_structure(core_sim):
    s = core_sim["signals"]
    for c in ["channel_1_correlation_credit_SRI", "channel_2_credit_loss_x_correlation",
              "channel_3_funding_stress_regime", "n_channels_active", "integrated_flag", "traditional_VaR_flag"]:
        assert c in s
    assert ((s["n_channels_active"] >= 2) == s["integrated_flag"].astype(bool)).all()


def test_corrected_mode_is_causal(sim):
    """Changing data after date T must not change corrected-mode signals before T."""
    df = sim.df.copy()
    base = integrated_early_warning_system(df, sim.asset_cols, NOTEBOOK_PARAMS.__class__())
    cut = df.index[3000]
    df2 = df.copy()
    df2.loc[df2.index > cut, "quality_spread"] += 5.0
    df2.loc[df2.index > cut, sim.asset_cols] *= 3
    alt = integrated_early_warning_system(df2, sim.asset_cols, NOTEBOOK_PARAMS.__class__())
    cols = ["integrated_flag", "traditional_VaR_flag", "n_channels_active"]
    assert base.loc[:cut, cols].equals(alt.loc[:cut, cols])


def test_lead_table_shape(core_sim):
    lt, fpr = lead_time_and_false_positive_analysis(core_sim["signals"], STRESS_WINDOWS)
    assert len(lt) == 3 and set(fpr.index) == {"integrated_flag", "traditional_VaR_flag"}
