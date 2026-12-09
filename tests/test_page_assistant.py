"""Page assistant, page guides, interactive controls and the Executive simulation."""
from pathlib import Path

import pytest

from src.ai.page_guides import PAGE_GUIDES, guide_for, match_faq
from src.ai.risk_copilot import ask
from src.services import model_service as ms
from src.utils.formatting import ordinal

ROOT = Path(__file__).resolve().parents[1]


def _app(path):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / path), default_timeout=300)
    at.session_state["sel_mode"] = ms.MODE_SIM
    return at


def test_ordinal():
    assert [ordinal(x) for x in (1, 2, 3, 4, 11, 12, 13, 21, 83, 100)] == \
        ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "83rd", "100th"]
    assert ordinal(float("nan")) == "n/a"


def test_every_guide_complete():
    for pid, g in PAGE_GUIDES.items():
        for k in ("title", "purpose", "how_to_read", "caveats", "examples"):
            assert g.get(k), (pid, k)
        assert "faq" in g and "controls" in g  # may be empty on simple pages; the overview answer still works
    assert guide_for("exec")["title"]


def test_offline_answer_uses_page_guide():
    ans = ask("Explain this page", {"page_id": "exec", "page_guide": guide_for("exec")}, "Plain-language explanation", [])
    assert ans.text and guide_for("exec")["title"].split()[0].lower() in ans.text.lower()


def test_faq_match_none_for_gibberish():
    assert match_faq("exec", "zzzz qqqq") in (None, "")


PAGES_WITH_ASSISTANT = ["app.py"] + [f"pages/{p.name}" for p in sorted((ROOT / "pages").glob("*.py"))
                                    if not p.name.startswith("8_")]


@pytest.mark.parametrize("page", PAGES_WITH_ASSISTANT)
def test_assistant_present_and_answers(page):
    at = _app(page).run()
    assert not at.exception, [e.value for e in at.exception]
    ex = [b for b in at.button if b.key and b.key.endswith("_ex0")]
    assert ex, "page assistant example button missing"
    ex[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    hist = [at.session_state[k] for k in at.session_state.keys() if k.startswith("pa_") and isinstance(at.session_state[k], list)]
    assert hist and hist[0][-1]["role"] == "assistant" and hist[0][-1]["content"]


def test_sidebar_reset_and_clear_buttons():
    at = _app("pages/1_Executive_Dashboard.py").run()
    labels = [b.label for b in at.button]
    assert any("Refresh" in l for l in labels) and any("Clear" in l for l in labels) and any("Reset" in l for l in labels)
    [b for b in at.button if "Reset" in b.label][0].click().run()
    assert not at.exception


def test_parameter_override_changes_results():
    args = (ms.MODE_SIM, tuple(__import__("src.utils.config", fromlist=["x"]).EQUITY_TICKERS), "2006-01-01", "2021-06-30", "cp_bill")
    base = ms.core_results(*args, False)["indicators"]
    alt = ms.core_results(*args, (False, (("sri_threshold_q", 0.8),)))["sri"]
    assert int(alt["SRI_flag"].sum()) != int(ms.core_results(*args, False)["sri"]["SRI_flag"].sum())
    assert len(base)
    with pytest.raises(ValueError):
        ms.params_for((False, (("sri_threshold_q", 5.0),)))


def test_exec_simulation_runs():
    at = _app("pages/1_Executive_Dashboard.py").run()
    [b for b in at.button if b.label == "Run simulation"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["pa_exec_sim"]["sri"] is not None
    [b for b in at.button if b.label == "Clear simulation"][0].click().run()
    assert "pa_exec_sim" not in at.session_state
