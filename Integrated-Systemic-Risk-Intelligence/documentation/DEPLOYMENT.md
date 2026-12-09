# Deployment (Streamlit Community Cloud)
1. Push the repository to GitHub (check `git status` shows no `secrets.toml`).
2. share.streamlit.io → **New app** → select repo, branch `main`, main file `app.py`; choose **Python 3.11** under *Advanced settings* (Streamlit Community Cloud takes the Python version from that dropdown; `runtime.txt` is kept for other hosts).
3. **Advanced settings → Secrets**: paste values following `.streamlit/secrets.toml.example`. All are optional.
   - Contact form needs `SMTP_*` + `CONTACT_RECIPIENT` (Gmail: use an App Password) **or** `FORMSPREE_ENDPOINT`.
   - Copilot LLM needs `LLM_API_KEY`.
4. Deploy. First load of Live mode downloads data (cached 12 h); use **Simulated** mode to verify the app offline.
5. Verify: each page loads; banner shows the correct data status; send a test message from the Developer page.

Local run: `pip install -r requirements.txt && streamlit run app.py`. Tests: `PYTHONPATH=. pytest -q`.
