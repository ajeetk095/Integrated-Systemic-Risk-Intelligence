"""
Mail-integrated contact form backend for the Developer page.

Two delivery backends, chosen by which secrets are configured:

1. SMTP (recommended, e.g. Gmail with an App Password):
       SMTP_HOST, SMTP_PORT (465 SSL or 587 STARTTLS), SMTP_USER, SMTP_PASSWORD,
       CONTACT_RECIPIENT (where messages are delivered; defaults to SMTP_USER)
2. Formspree (no mailbox credentials on the server):
       FORMSPREE_ENDPOINT = https://formspree.io/f/<form-id>

Security: header-injection defence (newlines stripped from name/subject), the
visitor's address goes in Reply-To (never From, which would fail SPF/DMARC),
length limits, honeypot field, per-session cooldown, generic error messages.
"""
from __future__ import annotations

import smtplib
import ssl
import time
from dataclasses import dataclass
from email.message import EmailMessage
from email.utils import formataddr, make_msgid

import requests

from ..utils.config import get_secret
from ..utils.logging_config import get_logger, redact
from ..utils.validation import ValidationError, sanitize_text, validate_email

log = get_logger(__name__)
COOLDOWN_SECONDS = 60


@dataclass
class ContactMessage:
    name: str
    email: str
    subject: str
    message: str
    honeypot: str = ""


def _smtp_settings() -> dict | None:
    user, pwd = get_secret("SMTP_USER"), get_secret("SMTP_PASSWORD")
    if not (user and pwd):
        return None
    host = get_secret("SMTP_HOST") or ("smtp.gmail.com" if user.lower().endswith(("@gmail.com", "@googlemail.com")) else None)
    if not host:
        return None
    try:
        port = int(get_secret("SMTP_PORT") or 465)
    except ValueError:
        port = 465
    # Google shows app passwords in 4 groups separated by spaces; SMTP wants them joined.
    return {"host": host, "port": port, "user": user.strip(), "password": pwd.replace(" ", ""),
            "recipient": (get_secret("CONTACT_RECIPIENT") or user).strip()}


def backend() -> str | None:
    if _smtp_settings():
        return "smtp"
    if get_secret("FORMSPREE_ENDPOINT"):
        return "formspree"
    return None


def validate(msg: ContactMessage) -> ContactMessage:
    if msg.honeypot:
        raise ValidationError("Submission rejected.")
    name = sanitize_text(msg.name, 100, allow_newlines=False)
    if len(name) < 2:
        raise ValidationError("Please enter your name.")
    email = validate_email(msg.email)
    subject = sanitize_text(msg.subject, 150, allow_newlines=False) or "Message from Systemic Risk Intelligence"
    body = sanitize_text(msg.message, 5000)
    if len(body) < 10:
        raise ValidationError("Message must be at least 10 characters.")
    return ContactMessage(name, email, subject, body)


def check_cooldown(last_sent: float | None, now: float | None = None) -> None:
    now = now or time.time()
    if last_sent and now - last_sent < COOLDOWN_SECONDS:
        raise ValidationError(f"Please wait {int(COOLDOWN_SECONDS - (now - last_sent))} s before sending another message.")


def build_email(msg: ContactMessage, sender: str, recipient: str) -> EmailMessage:
    em = EmailMessage()
    em["Subject"] = f"[Portfolio contact] {msg.subject}"
    em["From"] = formataddr(("Systemic Risk Intelligence", sender))
    em["To"] = recipient
    em["Reply-To"] = formataddr((msg.name, msg.email))
    em["Message-ID"] = make_msgid()
    em.set_content(f"Name: {msg.name}\nEmail: {msg.email}\n\n{msg.message}\n\n-- Sent via the Developer page contact form.")
    return em


def _send_smtp(msg: ContactMessage) -> None:
    c = _smtp_settings()
    host, port, user, pwd, recipient = c["host"], c["port"], c["user"], c["password"], c["recipient"]
    em = build_email(msg, user, recipient)
    ctx = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, context=ctx, timeout=20) as s:
            s.login(user, pwd)
            s.send_message(em)
    else:
        with smtplib.SMTP(host, port, timeout=20) as s:
            s.starttls(context=ctx)
            s.login(user, pwd)
            s.send_message(em)


def _send_formspree(msg: ContactMessage) -> None:
    r = requests.post(get_secret("FORMSPREE_ENDPOINT"), timeout=20, headers={"Accept": "application/json"},
                      data={"name": msg.name, "email": msg.email, "_replyto": msg.email,
                            "_subject": msg.subject, "message": msg.message})
    if r.status_code >= 400:
        raise RuntimeError(f"Formspree HTTP {r.status_code}")


def send(msg: ContactMessage) -> tuple[bool, str]:
    """Returns (ok, user-facing message). Never exposes credentials or raw provider errors."""
    clean = validate(msg)
    b = backend()
    if b is None:
        return False, "The contact form is not configured on this deployment yet (no mail secrets set)."
    try:
        _send_smtp(clean) if b == "smtp" else _send_formspree(clean)
        return True, "Thank you — your message has been sent. I'll reply to the email address you provided."
    except Exception as exc:  # noqa: BLE001
        log.warning("Contact delivery failed via %s: %s", b, type(exc).__name__)
        LAST_ERROR["detail"] = describe_error(exc)   # shown only in the owner diagnostics panel
        return False, "Sorry, the message could not be delivered right now. Please try again later."


LAST_ERROR: dict = {"detail": ""}


def describe_error(exc: Exception) -> str:
    """Human-readable, credential-free explanation of an SMTP/Formspree failure."""
    s = _smtp_settings()
    text = redact(f"{type(exc).__name__}: {exc}")
    if s:
        text = text.replace(s["password"], "***")
    hint = ""
    if isinstance(exc, smtplib.SMTPAuthenticationError):
        hint = (" → Login rejected. For Gmail you must use a 16-character App Password (needs 2-Step Verification), "
                "not your normal password, and SMTP_USER must be the full address.")
    elif isinstance(exc, (smtplib.SMTPConnectError, TimeoutError, OSError)) and not isinstance(exc, smtplib.SMTPException):
        hint = " → Could not reach the mail server: check SMTP_HOST/SMTP_PORT (465 = SSL, 587 = STARTTLS)."
    elif isinstance(exc, smtplib.SMTPRecipientsRefused):
        hint = " → The recipient address was refused; check CONTACT_RECIPIENT."
    elif isinstance(exc, ssl.SSLError):
        hint = " → TLS mismatch: use port 465 for SSL or 587 for STARTTLS."
    return text[:300] + hint


def test_connection() -> tuple[bool, str]:
    """Owner diagnostic: connect + log in (SMTP) or probe the endpoint (Formspree). Sends NO email."""
    b = backend()
    if b is None:
        return False, "No mail backend configured: need SMTP_USER + SMTP_PASSWORD (host defaults to Gmail) or FORMSPREE_ENDPOINT."
    try:
        if b == "smtp":
            c = _smtp_settings(); ctx = ssl.create_default_context()
            if c["port"] == 465:
                with smtplib.SMTP_SSL(c["host"], c["port"], context=ctx, timeout=20) as s:
                    s.login(c["user"], c["password"])
            else:
                with smtplib.SMTP(c["host"], c["port"], timeout=20) as s:
                    s.starttls(context=ctx); s.login(c["user"], c["password"])
            return True, f"SMTP login OK on {c['host']}:{c['port']}; messages will go to {c['recipient']}."
        r = requests.get(get_secret("FORMSPREE_ENDPOINT"), timeout=15)
        return (r.status_code < 500), f"Formspree endpoint reachable (HTTP {r.status_code})."
    except Exception as exc:  # noqa: BLE001
        msg = describe_error(exc)
        s = _smtp_settings()
        if s and isinstance(exc, smtplib.SMTPAuthenticationError) and len(s["password"]) != 16:
            msg += f" Note: the configured password has {len(s['password'])} characters after removing spaces; a Gmail App Password has exactly 16."
        return False, msg
