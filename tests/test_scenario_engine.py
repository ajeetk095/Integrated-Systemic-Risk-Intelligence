import numpy as np

from src.analytics.scenario_engine import PRESETS, Shock, nearest_correlation, run_scenario


def test_nearest_correlation_is_psd():
    R = np.array([[1, 0.95, -0.9], [0.95, 1, 0.95], [-0.9, 0.95, 1.0]])
    C = nearest_correlation(R)
    assert np.linalg.eigvalsh(C).min() > -1e-8 and np.allclose(np.diag(C), 1)


def _run(core, shock):
    ds = core["dataset"]
    return run_scenario(ds.df, ds.asset_cols, core["sri"], core["signals"], shock)


def test_zero_shock_reproduces_baseline(core_sim):
    out = _run(core_sim, Shock())
    assert np.isclose(out["baseline"]["AR"], out["shocked"]["AR"])
    assert np.isclose(out["baseline"]["VaR99_1d_eqw"], out["shocked"]["VaR99_1d_eqw"])
    assert "SIMULATED SCENARIO" in out["label"]


def test_stress_shock_increases_risk(core_sim):
    out = _run(core_sim, PRESETS["2008-style funding & credit shock"])
    assert out["shocked"]["AR"] > out["baseline"]["AR"]
    assert out["shocked"]["VaR99_1d_eqw"] > out["baseline"]["VaR99_1d_eqw"]
    assert out["shocked"]["n_channels_active"] >= out["baseline"]["n_channels_active"] or out["shocked"]["integrated_warning"]
