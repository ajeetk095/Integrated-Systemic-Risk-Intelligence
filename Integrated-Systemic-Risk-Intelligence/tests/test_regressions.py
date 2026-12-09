"""Regression tests for defects found in the ZIP audit."""

import pandas as pd

from src.services.export_service import metadata_block, to_excel_bytes, to_pdf_bytes
from src.utils.logging_config import get_logger


def test_pdf_export_builds_valid_pdf():
    m = metadata_block("Report — ≥2 channels “q” ₹", "2020", ["a"], "src", "Simulated", "m")
    t = {"Table — é": pd.DataFrame({"x": [1.5, 2.5], "y": ["a", "b"]})}
    out = to_pdf_bytes("Title — ≥", m, t, notes=["note one", "note two"])
    assert out[:5] == b"%PDF-" and len(out) > 1000
    assert to_excel_bytes(t, m)[:2] == b"PK"


def test_logging_keeps_numeric_args_and_still_redacts(capsys):
    log = get_logger("regression-probe")
    log.warning("%s attempt %d/%d failed: %s", "Yahoo", 1, 3, "ProviderError")
    log.warning("request failed https://x/?apikey=SUPERSECRET and Bearer abc.def")
    err = capsys.readouterr().err
    assert "Logging error" not in err
    assert "attempt 1/3 failed" in err
    assert "SUPERSECRET" not in err and "abc.def" not in err


def test_copilot_missing_lead_is_worded_properly():
    from src.ai.risk_copilot import _lead, _ord
    assert _lead(None) == "no early flag" and _lead(float("nan")) == "no early flag" and _lead(26.0) == "lead 26 d"
    assert [_ord(x) for x in (1, 2, 3, 11, 12, 21, 83, 90)] == ["1st", "2nd", "3rd", "11th", "12th", "21st", "83rd", "90th"]


def test_core_rejects_too_few_assets():
    import pytest

    from src.services import model_service as ms
    from src.utils.validation import ValidationError
    with pytest.raises(ValidationError):
        ms.core_results(ms.MODE_SIM, ("XLF",), "2006-01-01", "2021-06-30", "cp_bill", False)


def test_error_banner_escapes_html(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from src.services import model_service as ms
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(ms, "core_results", lambda *a: (_ for _ in ()).throw(RuntimeError("<img src=x onerror=alert(1)>")))
    at = AppTest.from_file(str(root / "pages/1_Executive_Dashboard.py"), default_timeout=120).run()
    html = " ".join(str(m.value) for m in at.markdown)
    assert "<img src=x" not in html and "&lt;img" in html
