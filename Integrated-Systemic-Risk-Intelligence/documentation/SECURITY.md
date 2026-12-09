# Security
- No credentials in source, notebooks or tests. `.streamlit/secrets.toml` is git-ignored; only `secrets.toml.example` (placeholders) is committed.
- Secrets read via `get_secret` (env → `st.secrets`); logs pass through a redacting filter.
- CI fails if `secrets.toml` is committed or a key-like string appears in code/notebooks.
- Contact form: server-side validation, header-injection stripping, honeypot, 60 s cooldown, visitor address in `Reply-To` only, no storage of messages.
- User questions are length-limited and sanitized before reaching the LLM.
- **Action required:** the original notebook exposed a FRED and an EIA API key. They were redacted here but remain in the original file's history — **rotate both keys**.

## Connector keys
All provider keys are read via `get_secret` only. EIA and Polygon/OilPriceAPI keys are sent in headers; Alpha Vantage and FMP require
a query parameter, so every connector error is scrubbed of the key value before display or logging (tested). Auth/plan errors are not retried.
