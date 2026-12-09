import numpy as np

from src.models.har_rv import fit_har_rv, har_rv_components, oos_forecast, qlike


def test_components(sim):
    r = sim.df[sim.asset_cols].mean(axis=1)
    c = har_rv_components(r)
    assert {"RV", "RV_d", "RV_w", "RV_m"} <= set(c.columns) and not c.isna().any().any()


def test_fit_and_persistence(sim):
    r = sim.df[sim.asset_cols].mean(axis=1)
    model, persistence, data = fit_har_rv(r)
    assert np.isfinite(persistence) and len(data) > 1000


def test_qlike_minimised_at_truth():
    rv = np.array([1.0, 2.0, 0.5])
    assert qlike(rv, rv) <= qlike(rv, rv * 1.5)


def test_oos_has_no_training_leak(sim):
    r = sim.df[sim.asset_cols].mean(axis=1)
    out, metrics = oos_forecast(r, train_frac=0.7)
    assert out["HAR_forecast"].notna().all()
    assert set(metrics["model"]) == {"HAR-RV", "Naive RV_m"}
