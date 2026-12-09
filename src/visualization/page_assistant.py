"""
Per-page assistant: a compact chat (popover) on every page that explains what the page shows and how to read it.
It answers from the page guide plus the computed outputs; with an LLM key configured it uses the same grounded
copilot as the AI Risk Copilot page, otherwise a rule-based fallback. Nothing here changes any result.
"""
from __future__ import annotations

import streamlit as st

from ..ai.context_builder import build_context
from ..ai.page_guides import guide_for
from ..ai.llm_client import load_config
from ..ai.risk_copilot import ask
from ..utils.validation import ValidationError


def _context(page_id: str, bundle) -> dict:
    g = guide_for(page_id)
    page = {"page_id": page_id, "page_guide": {k: g[k] for k in ("title", "purpose", "how_to_read", "controls", "caveats")}}
    if bundle is not None:
        try:
            # page guide first, so it survives the context-size truncation applied before the LLM call
            return {**page, **build_context(bundle)}
        except Exception:  # noqa: BLE001 - a context problem must never break the page
            pass
    return page


def page_assistant(page_id: str, bundle=None) -> None:
    g = guide_for(page_id)
    key = f"pa_{page_id}"
    hist = st.session_state.setdefault(key, [])

    def _pick(q):
        st.session_state[f"{key}_pending"] = q

    st.divider()
    with st.popover("💬 Ask about this page", help="A short assistant that explains this page and how to read it."):
        st.markdown(f"**{g['title']} assistant**")
        cfg = load_config()
        st.caption("Explains what you are looking at, from the page guide and the computed outputs. It does not change any "
                   "result and is not investment advice. "
                   + (f"Connected to an LLM ({cfg.model})." if cfg.configured
                      else "No LLM key found, so answers are rule-based."))
        for i, ex in enumerate(g["examples"]):
            st.button(ex, key=f"{key}_ex{i}", on_click=_pick, args=(ex,), width="stretch")
        box = st.container()
        with st.form(f"{key}_form", clear_on_submit=True):
            typed = st.text_input("Your question", max_chars=500, placeholder="e.g. What does the red shading mean?",
                                  label_visibility="collapsed")
            sent = st.form_submit_button("Ask", width="stretch")
        q = (typed.strip() if sent and typed.strip() else None) or st.session_state.pop(f"{key}_pending", None)
        if q:
            hist.append({"role": "user", "content": q})
            try:
                with st.spinner("Thinking…"):
                    ans = ask(q, _context(page_id, bundle), "Plain-language explanation", hist[:-1])
                text = ans.text + f"\n\n_Source: {ans.source}._"
                if ans.warning:
                    text += f"\n\n⚠ {ans.warning}"
            except ValidationError as exc:
                text = f"⚠ {exc}"
            hist.append({"role": "assistant", "content": text})
        with box:
            for m in hist:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
        if hist and st.button("Clear this chat", key=f"{key}_clear", on_click=lambda: st.session_state.update({key: []})):
            pass
