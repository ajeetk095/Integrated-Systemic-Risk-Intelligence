"""
Provider-agnostic LLM client for any OpenAI-compatible chat-completions API
(default: OpenRouter). Configuration comes only from env vars / Streamlit
secrets:

    LLM_API_KEY      (or OPENROUTER_API_KEY)
    LLM_BASE_URL     default https://openrouter.ai/api/v1
    LLM_MODEL        default openrouter/auto

The key is sent only in the Authorization header from the server side; it is
never rendered in the UI, logged, or included in exceptions shown to users.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import requests

from ..utils.config import get_secret
from ..utils.logging_config import get_logger, redact

log = get_logger(__name__)

DEFAULT_BASE = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/auto"


class LLMUnavailable(RuntimeError):
    pass


@dataclass
class LLMConfig:
    api_key: str | None
    base_url: str
    model: str
    timeout: int = 60
    max_tokens: int = 900
    temperature: float = 0.2

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


def _provider_msg(r, key: str) -> str:
    """Provider's own error text (e.g. OpenRouter {'error': {'message': ...}}), key scrubbed."""
    try:
        j = r.json()
        e = j.get("error", j)
        m = e.get("message") if isinstance(e, dict) else str(e)
    except Exception:  # noqa: BLE001
        m = (getattr(r, "text", "") or "")[:200]
    return redact(str(m or ""))[:250].replace(key or "\0", "***")


def test_connection(cfg: "LLMConfig | None" = None) -> tuple[bool, str]:
    """Tiny real request (max_tokens=5) so the owner can see the exact failure reason."""
    cfg = cfg or load_config()
    try:
        chat([{"role": "user", "content": "Reply with the single word: ok"}], LLMConfig(cfg.api_key, cfg.base_url, cfg.model,
             timeout=30, max_tokens=5), retries=0)
        return True, f"OK — model '{cfg.model}' at {cfg.base_url} responded."
    except LLMUnavailable as exc:
        return False, str(exc)


def load_config() -> LLMConfig:
    return LLMConfig(
        api_key=get_secret("LLM_API_KEY") or get_secret("OPENROUTER_API_KEY"),
        base_url=(get_secret("LLM_BASE_URL") or DEFAULT_BASE).rstrip("/"),
        model=get_secret("LLM_MODEL") or DEFAULT_MODEL,
    )


def chat(messages: list[dict], cfg: LLMConfig | None = None, retries: int = 2) -> str:
    cfg = cfg or load_config()
    if not cfg.configured:
        raise LLMUnavailable("No LLM API key configured.")
    headers = {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json",
               "HTTP-Referer": "https://streamlit.io", "X-Title": "Systemic Risk Intelligence"}
    body = {"model": cfg.model, "messages": messages, "max_tokens": cfg.max_tokens, "temperature": cfg.temperature}
    last = "unknown error"
    for attempt in range(retries + 1):
        try:
            r = requests.post(f"{cfg.base_url}/chat/completions", json=body, headers=headers, timeout=cfg.timeout)
            if r.status_code == 429:
                last = "rate limited by the LLM provider (HTTP 429)"
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code in (401, 403):
                raise LLMUnavailable(f"The provider rejected the API key (HTTP {r.status_code}). Check the key is valid, "
                                     "not revoked, and has no extra spaces/quotes. " + _provider_msg(r, cfg.api_key))
            if r.status_code == 402:
                raise LLMUnavailable("The provider says the account has insufficient credits (HTTP 402). Add credits or use "
                                     "a free model via LLM_MODEL. " + _provider_msg(r, cfg.api_key))
            if r.status_code in (400, 404):
                raise LLMUnavailable(f"The provider rejected the request (HTTP {r.status_code}) — the model name "
                                     f"'{cfg.model}' may be invalid or unavailable to your account. " + _provider_msg(r, cfg.api_key))
            if r.status_code >= 400:
                last = f"LLM provider returned HTTP {r.status_code}. " + _provider_msg(r, cfg.api_key)
                time.sleep(1 + attempt)
                continue
            data = r.json()
            content = data["choices"][0]["message"]["content"]
            if not content:
                raise LLMUnavailable("Empty response from LLM provider.")
            return content.strip()
        except LLMUnavailable:
            raise
        except requests.RequestException as exc:
            last = f"network error contacting LLM provider ({type(exc).__name__})"
        except (KeyError, IndexError, ValueError):
            last = "malformed response from LLM provider"
    log.warning("LLM call failed: %s", last)
    raise LLMUnavailable(last)
