"""End-to-end: every page renders in SIMULATED mode without exceptions (Streamlit AppTest)."""
from pathlib import Path

import pytest

from src.ai.context_builder import build_context
from src.ai.risk_copilot import ask
from src.services import model_service as ms
from src.utils.config import EQUITY_TICKERS

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["app.py"] + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "pages").glob("*.py"))


def _app(path):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / path), default_timeout=300)
    at.session_state["sel_mode"] = ms.MODE_SIM
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = _app(page).run()
    assert not at.exception, [e.value for e in at.exception]


def test_simulated_banner_shown():
    at = _app("pages/1_Executive_Dashboard.py").run()
    html = " ".join(str(m.value) for m in at.markdown)
    assert "SIMULATED" in html.upper()


def test_copilot_fallback_grounded():
    b = ms.run_full_analysis(ms.MODE_SIM, tuple(EQUITY_TICKERS), "2006-01-01", "2021-06-30", "cp_bill", False)
    ctx = build_context(b)
    ans = ask("Did the integrated model provide an earlier warning than VaR?", ctx, list(__import__("src.ai.prompts", fromlist=["x"]).STYLE_HINTS)[0])
    assert "fallback" in ans.source.lower() and ans.text
