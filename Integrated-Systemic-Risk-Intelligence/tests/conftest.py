import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")


@pytest.fixture(autouse=True)
def _no_secrets(monkeypatch):
    """Tests never use real credentials or the network-backed LLM/mail paths."""
    for k in ["FRED_API_KEY", "LLM_API_KEY", "OPENROUTER_API_KEY", "SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD",
              "CONTACT_RECIPIENT", "FORMSPREE_ENDPOINT"]:
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(scope="session")
def sim():
    from src.data.preprocessing import build_simulated_dataset
    return build_simulated_dataset()


@pytest.fixture(scope="session")
def core_sim():
    from src.services import model_service as ms
    from src.utils.config import EQUITY_TICKERS
    return ms.core_results(ms.MODE_SIM, tuple(EQUITY_TICKERS), "2006-01-01", "2021-06-30", "cp_bill", False)


@pytest.fixture
def toy_returns():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=600)
    common = rng.normal(0, 0.01, len(idx))
    data = {f"A{i}": common * (0.5 + i / 10) + rng.normal(0, 0.01, len(idx)) for i in range(6)}
    return pd.DataFrame(data, index=idx)
