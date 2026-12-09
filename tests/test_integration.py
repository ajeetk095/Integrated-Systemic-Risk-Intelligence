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


def _click(page, label):
    at = _app(page).run()
    btn = [b for b in at.button if b.label.startswith(label)][0]
    btn.click().run()
    return at


@pytest.mark.parametrize("page,label", [
    ("pages/7_Model_Diagnostics.py", "Build export files"),
    ("pages/3_Systemic_Risk_Models.py", "Run sensitivity grid"),
    ("pages/3_Systemic_Risk_Models.py", "Compute rolling bootstrap band"),
])
def test_buttons_do_not_crash(page, label):
    at = _click(page, label)
    assert not at.exception, [e.value for e in at.exception]


def test_export_buttons_produce_files():
    at = _click("pages/7_Model_Diagnostics.py", "Build export files")
    labels = [d.label for d in at.get("download_button")]
    assert any("PDF" in x for x in labels) and any("Excel" in x for x in labels)


def test_live_monitoring_short_window_does_not_crash():
    import datetime as dt
    at = _app("pages/2_Live_Risk_Monitoring.py").run()
    s = [x for x in at.slider if x.label == "Display window"][0]
    lo, hi = s.value
    s.set_value((hi - dt.timedelta(days=5), hi)).run()
    assert not at.exception, [e.value for e in at.exception]
