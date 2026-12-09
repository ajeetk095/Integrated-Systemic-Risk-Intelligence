"""Input validation helpers shared by the UI, services and AI layer."""
from __future__ import annotations

import re
from datetime import date

import pandas as pd

from .config import EQUITY_TICKERS

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9.\-]{1,190}\.[A-Za-z]{2,24}$")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ValidationError(ValueError):
    pass


def validate_date_range(start, end, min_days: int = 400) -> tuple[pd.Timestamp, pd.Timestamp]:
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    if s >= e:
        raise ValidationError("Start date must be before end date.")
    if e > pd.Timestamp(date.today()) + pd.Timedelta(days=1):
        raise ValidationError("End date cannot be in the future.")
    if (e - s).days < min_days:
        raise ValidationError(
            f"Select at least {min_days} calendar days: rolling 60-day windows and 252-day z-scores need warm-up."
        )
    return s, e


def validate_tickers(tickers: list[str]) -> list[str]:
    clean = [t.strip().upper() for t in tickers if t and t.strip()]
    bad = [t for t in clean if t not in EQUITY_TICKERS]
    if bad:
        raise ValidationError(f"Unsupported tickers: {bad}. Supported: {EQUITY_TICKERS}")
    if len(clean) < 3:
        raise ValidationError("Select at least 3 assets for PCA / correlation analysis.")
    return clean


def validate_email(email: str) -> str:
    email = (email or "").strip()
    if not _EMAIL_RE.match(email):
        raise ValidationError("Please enter a valid email address.")
    return email


def sanitize_text(text: str, max_len: int, allow_newlines: bool = True) -> str:
    """Strip control characters, optionally newlines (header-injection defence), and cap length."""
    text = _CTRL_RE.sub("", text or "")
    if not allow_newlines:
        text = text.replace("\r", " ").replace("\n", " ")
    return text.strip()[:max_len]


def validate_user_question(q: str, max_len: int = 2000) -> str:
    q = sanitize_text(q, max_len)
    if len(q) < 3:
        raise ValidationError("Question is too short.")
    return q
