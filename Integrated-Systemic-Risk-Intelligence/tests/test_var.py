import numpy as np
import pandas as pd

from src.models.var_models import backtest_var, basel_zone, historical_var, kupiec_pof


def test_basel_zones():
    assert [basel_zone(x) for x in (0, 4, 5, 9, 10)] == ["Green", "Green", "Yellow", "Yellow", "Red"]


def test_kupiec_correct_rate_not_rejected():
    b = pd.Series([1] * 10 + [0] * 990)
    assert kupiec_pof(b, 0.99)["p_value"] > 0.5
    assert kupiec_pof(pd.Series([1] * 60 + [0] * 940), 0.99)["p_value"] < 0.01


def test_corrected_var_excludes_today():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300)); r.iloc[-1] = -0.5
    v_faith = historical_var(r, window=250, conf=0.99, faithful=True)
    v_corr = historical_var(r, window=250, conf=0.99, faithful=False)
    # today's crash moves the faithful (look-ahead) threshold but not the corrected one
    assert v_faith.iloc[-1] != v_corr.iloc[-1]
    # corrected threshold at t equals the faithful threshold at t-1 (info known at t-1)
    assert np.isclose(v_corr.iloc[-1], v_faith.iloc[-2])


def test_backtest_runs(sim):
    m = sim.df[sim.asset_cols].mean(axis=1)
    v = historical_var(m, faithful=False)
    out = backtest_var(m, v, 0.99)
    assert out["basel_zone_last_250"] in {"Green", "Yellow", "Red"} and 0 <= out["p_value"] <= 1
