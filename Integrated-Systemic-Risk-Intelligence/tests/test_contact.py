import pytest

from src.services import contact_service as cs
from src.utils.validation import ValidationError


def _msg(**kw):
    d = dict(name="Jane", email="jane@example.com", subject="Hello", message="A genuine message body.", honeypot="")
    d.update(kw)
    return cs.ContactMessage(**d)


def test_not_configured_reports_honestly():
    assert cs.backend() is None
    ok, msg = cs.send(_msg())
    assert not ok and "not configured" in msg.lower()


def test_honeypot_blocks(monkeypatch):
    monkeypatch.setenv("FORMSPREE_ENDPOINT", "https://formspree.io/f/test")
    called = []
    monkeypatch.setattr(cs, "_send_formspree", lambda m: called.append(m))
    with pytest.raises(ValidationError):
        cs.send(_msg(honeypot="http://spam"))
    assert not called


def test_header_injection_rejected():
    clean = cs.validate(_msg(subject="hi\r\nBcc: x@y.z"))
    assert "\n" not in clean.subject and "\r" not in clean.subject
    e = cs.build_email(clean, "bot@site.com", "owner@site.com")
    assert e["Bcc"] is None


def test_cooldown():
    with pytest.raises(ValidationError):
        cs.check_cooldown(100.0, now=120.0)
    cs.check_cooldown(100.0, now=200.0)


def test_smtp_email_uses_reply_to():
    e = cs.build_email(cs.validate(_msg()), "bot@site.com", "owner@site.com")
    assert "jane@example.com" in e["Reply-To"] and "bot@site.com" in e["From"]


def test_formspree_path(monkeypatch):
    monkeypatch.setenv("FORMSPREE_ENDPOINT", "https://formspree.io/f/test")
    sent = []
    monkeypatch.setattr(cs, "_send_formspree", lambda m: sent.append(m))
    ok, msg = cs.send(_msg())
    assert ok and sent
