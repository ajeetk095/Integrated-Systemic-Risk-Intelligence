# AI Architecture
`context_builder.build_context` assembles a JSON snapshot (latest indicators, risk level, channel states, crisis summaries,
evaluation, eight-improvement verdicts, limitations). `risk_copilot.ask` validates the question, then calls an
OpenAI-compatible endpoint (`LLM_BASE_URL`, default OpenRouter; `LLM_MODEL`, `LLM_API_KEY`) with a system prompt that forbids
facts outside the context and requires `[Data]`, `[Model]`, `[Interpretation]` tags. If no key is set or the call fails, a
rule-based fallback answers from the same context and the UI says so. Keys come only from environment variables or
Streamlit secrets. The quantitative engine never depends on the LLM.
