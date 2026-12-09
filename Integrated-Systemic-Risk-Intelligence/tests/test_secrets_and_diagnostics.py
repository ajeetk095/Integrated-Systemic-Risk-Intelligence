import smtplib

import pytest

from src.ai import llm_client as lc
from src.services import contact_service as cs
from src.utils import config


class FakeSecrets(dict):
    pass


def _patch_st(monkeypatch, data):
    import streamlit as st
    monkeypatch.setattr(st, "secrets", FakeSecrets(data), raising=False)


def test_flat_and_nested_secrets_found(monkeypatch):
    _patch_st(monkeypatch, {"OPENROUTER_API_KEY": " sk-or-abc ", "mail": {"SMTP_USER": "me@gmail.com", "smtp_password": "abcd efgh ijkl mnop"}})
    assert config.get_secret("OPENROUTER_API_KEY") == "sk-or-abc"
    assert lc.load_config().api_key == "sk-or-abc" and lc.load_config().configured
    assert cs.backend() == "smtp"
    s = cs._smtp_settings()
    assert s["host"] == "smtp.gmail.com" and s["password"] == "abcdefghijklmnop" and s["recipient"] == "me@gmail.com"


def test_aliases(monkeypatch):
    _patch_st(monkeypatch, {"EMAIL_USER": "a@b.co", "EMAIL_PASSWORD": "pw", "SMTP_HOST": "smtp.b.co", "RECIPIENT_EMAIL": "o@b.co"})
    s = cs._smtp_settings()
    assert (s["user"], s["host"], s["recipient"]) == ("a@b.co", "smtp.b.co", "o@b.co")


def test_non_gmail_without_host_is_not_configured(monkeypatch):
    _patch_st(monkeypatch, {"SMTP_USER": "a@corp.com", "SMTP_PASSWORD": "pw"})
    assert cs.backend() is None


def test_llm_error_messages_are_specific(monkeypatch):
    class R:
        def __init__(self, code, js): self.status_code, self._j, self.text = code, js, ""
        def json(self): return self._j
    cfg = lc.LLMConfig("sk-secret", "https://x/api/v1", "m/x")
    for code, js, frag in [(401, {"error": {"message": "No auth sk-secret"}}, "rejected the API key"),
                           (402, {"error": {"message": "Insufficient credits"}}, "insufficient credits"),
                           (404, {"error": {"message": "No endpoints found"}}, "model name")]:
        monkeypatch.setattr(lc.requests, "post", lambda *a, _c=code, _j=js, **k: R(_c, _j))
        with pytest.raises(lc.LLMUnavailable) as e:
            lc.chat([{"role": "user", "content": "hi"}], cfg, retries=0)
        assert frag in str(e.value) and "sk-secret" not in str(e.value)


def test_smtp_auth_hint(monkeypatch):
    _patch_st(monkeypatch, {"SMTP_USER": "a@gmail.com", "SMTP_PASSWORD": "pw"})
    msg = cs.describe_error(smtplib.SMTPAuthenticationError(535, b"Username and Password not accepted pw"))
    assert "App Password" in msg and "pw" not in msg.replace("Password", "")


def test_smtp_test_connection_reports_failure(monkeypatch):
    _patch_st(monkeypatch, {"SMTP_USER": "a@gmail.com", "SMTP_PASSWORD": "pw"})
    def boom(*a, **k): raise smtplib.SMTPAuthenticationError(535, b"nope")
    monkeypatch.setattr(cs.smtplib, "SMTP_SSL", boom)
    ok, msg = cs.test_connection()
    assert not ok and "App Password" in msg


def test_user_style_nested_toml_with_real_streamlit_secrets(tmp_path):
    """Mirrors a layout with [smtp]/[email] tables and API keys that end up nested under [email]. Fake values only."""
    import subprocess, sys, textwrap
    (tmp_path / ".streamlit").mkdir()
    (tmp_path / ".streamlit" / "secrets.toml").write_text(textwrap.dedent('''
        [smtp]
        host = "smtp.gmail.com"
        port = 465
        user = "me@gmail.com"
        password = "abcd efgh ijkl mnop"
        [email]
        smtp_host = "smtp.gmail.com"
        smtp_port = 465
        username = "me@gmail.com"
        password = "abcd efgh ijkl mnop"
        to_address = "owner@example.com"
        FRED_API_KEY = "fred-fake"
        OPENROUTER_API_KEY = "sk-or-fake"
        POLYGON_API_KEY = "poly-fake"
    '''))
    root = str(__import__("pathlib").Path(__file__).resolve().parents[1])
    code = ("import streamlit as st; st.secrets.items(); "
            "from src.utils.config import get_secret as g; from src.services import contact_service as cs; from src.ai.llm_client import load_config;"
            "s=cs._smtp_settings(); print(cs.backend(), s['user'], s['host'], s['port'], s['password'], s['recipient'], "
            "g('FRED_API_KEY'), load_config().api_key, g('POLYGON_API_KEY'))")
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={**__import__("os").environ, "PYTHONPATH": root},
                         capture_output=True, text=True).stdout.split()
    assert out == ["smtp", "me@gmail.com", "smtp.gmail.com", "465", "abcdefghijklmnop", "owner@example.com",
                   "fred-fake", "sk-or-fake", "poly-fake"], out


def test_unrelated_section_credentials_are_never_used_for_smtp(tmp_path):
    import os, pathlib, subprocess, sys, textwrap
    (tmp_path / ".streamlit").mkdir()
    (tmp_path / ".streamlit" / "secrets.toml").write_text(textwrap.dedent('''
        [database]
        user = "dbadmin"
        password = "DB-PASSWORD"
        host = "db.internal"
        [smtp]
        user = "me@gmail.com"
        password = "mail-password"
    '''))
    root = str(pathlib.Path(__file__).resolve().parents[1])
    code = ("import streamlit as st; st.secrets.items(); from src.services import contact_service as cs;"
            "s=cs._smtp_settings(); print(s['user'], s['password'], s['host'])")
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={**os.environ, "PYTHONPATH": root},
                         capture_output=True, text=True).stdout.split()
    assert out == ["me@gmail.com", "mail-password", "smtp.gmail.com"], out
