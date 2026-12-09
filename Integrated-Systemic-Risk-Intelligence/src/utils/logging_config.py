"""Logging setup with a filter that masks anything resembling a credential."""
from __future__ import annotations

import logging
import re

_SECRET_PATTERNS = [
    re.compile(r"(api[_-]?key=)[^&\s]+", re.I),
    re.compile(r"(sk-[a-z0-9-]{6})[a-z0-9-]+", re.I),
    re.compile(r"(Bearer\s+)[^\s]+", re.I),
    re.compile(r"(password['\"]?\s*[:=]\s*)[^\s,]+", re.I),
]


def redact(text: str) -> str:
    for pat in _SECRET_PATTERNS:
        text = pat.sub(lambda m: m.group(1) + "***", text)
    return text


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Format first (so %d/%s args keep their types), then mask credentials in the final text.
        try:
            text = record.getMessage()
        except Exception:  # noqa: BLE001 - malformed log call; keep the raw template
            text = str(record.msg)
        record.msg, record.args = redact(text), None
        return True


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
        h.addFilter(RedactingFilter())
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
