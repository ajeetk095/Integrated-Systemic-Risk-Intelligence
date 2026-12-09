"""
Per-page assistant: a compact chat (popover) on every page that explains what the page shows and how to read it.
It answers from the page guide plus the computed outputs; with an LLM key configured it uses the same grounded
copilot as the AI Risk Copilot page, otherwise a rule-based fallback. Nothing here changes any result.
"""
from __future__ import annotations

import streamlit as st

from ..ai.context_builder import build_context
from ..ai.page_guides import guide_for
from ..ai.risk_copilot import ask
from ..utils.validation import ValidationError


def _context(page_id: str, bundle) -> dict:
    g = guide_for(page_id)
    page = {"page_id": page_id, "page_guide": {k: g[k] for k in ("title", "purpose", "how_to_read", "controls", "caveats")}}
    if bundle is not None:
        try:
            return build_context(bundle, page)
        except Exception:  # noqa: BLE001 - a context problem must never break the page
            pass
    return page


def page_assistant(page_id: str, bundle=None) -> None:
    g = guide_for(page_id)
    key = f"pa_{page_id}"
    hist = st.session_state.setdefault(key, [])

    def _pick(q):
        st.session_state[f"{key}_pending"] = q

    with st.popover("💬 Ask about this page", help="A short assistant that explains this page and how to read it."):
        st.markdown(f"**{g['title']} assistant**")
        st.caption("Explains what you are looking at. Answers come from the page guide and the computed outputs — "
                   "it does not change any result and is not investment advice.")
        for i, ex in enumerate(g["examples"]):
            st.button(ex, key=f"{key}_ex{i}", on_click=_pick, args=(ex,), width="stretch")
        for m in hist:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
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
                text = ans.text + (f"\n\n_{ans.warning}_" if ans.warning and "No LLM API key" not in ans.warning else "")
            except ValidationError as exc:
                text = f"⚠ {exc}"
            hist.append({"role": "assistant", "content": text})
            st.rerun()
        if hist and st.button("Clear this chat", key=f"{key}_clear"):
            st.session_state[key] = []
            st.rerun()
