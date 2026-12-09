import streamlit as st

from src.ai.context_builder import build_context, crisis_context, to_json
from src.ai.llm_client import load_config, test_connection
from src.utils.config import get_secret
from src.ai.prompts import STYLE_HINTS
from src.ai.risk_copilot import ask
from src.services import model_service as ms
from src.utils.validation import ValidationError
from src.visualization.dashboards import load_core, page_setup, sidebar, status_banner
from src.visualization.profile import profile_footer

page_setup("AI Risk Copilot", "🤖")
sel = sidebar()
st.title("AI Risk Copilot")
st.caption("An interpretation layer over the platform's computed outputs. It receives a validated JSON snapshot — never raw "
           "guesses — and tags statements as [Data], [Model] or [Interpretation]. The quantitative engine works without it.")
b = load_core(sel)
if b is None:
    st.stop()
status_banner(b)

cfg = load_config()
c = st.columns([1, 1, 1.3])
c[0].markdown(f"**LLM status:** {'🟢 configured' if cfg.configured else '⚪ not configured — rule-based fallback'}")
c[1].markdown(f"**Model:** `{cfg.model if cfg.configured else 'n/a'}`")
style = c[2].selectbox("Answer style", list(STYLE_HINTS))

if str(get_secret("SHOW_DIAGNOSTICS", "")).lower() in ("1", "true", "yes"):
    with st.expander("🔧 Owner diagnostics (enabled by SHOW_DIAGNOSTICS)"):
        st.write({"key found": cfg.configured, "base_url": cfg.base_url, "model": cfg.model})
        if st.button("Test LLM connection (tiny request)"):
            ok, msg = test_connection(cfg)
            (st.success if ok else st.error)(msg)

with st.spinner("Assembling validated context (full analysis)…"):
    full = ms.run_full_analysis(*sel.args)
extra = crisis_context(st.session_state["crisis_summaries"]) if st.session_state.get("crisis_summaries") else None
ctx = build_context(full, extra)

with st.expander("Context sent to the AI (validated platform outputs)"):
    st.code(to_json(ctx), language="json")

examples = ["What does the current systemic risk indicator mean?", "Which indicators are contributing most to the current risk level?",
            "How has funding stress changed?", "Did the integrated model provide an earlier warning than VaR?",
            "Compare the three historical crisis periods.", "Explain the PCA output in simple language.",
            "Explain the DCC-GARCH results.", "What are the limitations of the current analysis?",
            "Summarize the eight improvements and whether they were demonstrated."]
st.markdown("**Try a question:**")
ec = st.columns(3)
for i, q in enumerate(examples):
    if ec[i % 3].button(q, key=f"ex{i}", width="stretch"):
        st.session_state["pending_q"] = q

st.session_state.setdefault("chat", [])
for m in st.session_state["chat"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("meta"):
            st.caption(m["meta"])

q = st.chat_input("Ask about the platform's risk outputs…") or st.session_state.pop("pending_q", None)
if q:
    st.session_state["chat"].append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking…"):
                ans = ask(q, ctx, style, st.session_state["chat"][:-1])
            if ans.warning:
                st.info(ans.warning)
            st.markdown(ans.text)
            meta = f"Source: {ans.source} · grounded on: {', '.join(ans.grounded_keys)} · AI-generated interpretation — verify against the pages."
            st.caption(meta)
            st.session_state["chat"].append({"role": "assistant", "content": ans.text, "meta": meta})
        except ValidationError as exc:
            st.error(str(exc))

if st.session_state["chat"] and st.button("Clear conversation"):
    st.session_state["chat"] = []
    st.rerun()
st.caption("Not investment advice. The AI has not independently verified any market fact; all numbers come from the context above.")
profile_footer()
