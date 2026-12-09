import time

import streamlit as st

from src.services import contact_service as cs
from src.services.contact_service import ContactMessage, backend, check_cooldown, send
from src.utils.config import get_secret
from src.utils.validation import ValidationError
from src.visualization.page_assistant import page_assistant
from src.visualization.dashboards import page_setup, sidebar
from src.visualization.profile import avatar_html, links_html, profile_footer

page_setup("Developer", "👤")
sidebar()

st.title("About the Developer")
left, right = st.columns([1.35, 1], gap="large")

with left:
    pic, card_col = st.columns([1, 2.2], vertical_alignment="center")
    pic.markdown(avatar_html(150), unsafe_allow_html=True)
    with card_col:
        st.markdown("""
<div class='sri-card'>
<div class='lbl'>Developer</div>
<div class='val' style='font-family:IBM Plex Sans'>Ajeet Kumar</div>
<div class='sub'>Quantitative finance · Financial engineering · Bangalore, India</div>
</div>
""", unsafe_allow_html=True)
        st.markdown(links_html(), unsafe_allow_html=True)
    st.markdown("""
Hi, I'm **Ajeet Kumar**, an aspiring quantitative finance professional based in Bangalore. I hold a **B.Tech in Information
Technology** (Dr. A.P.J. Abdul Kalam Technical University), an **M.Tech in Computer Science and Engineering** (Netaji Subhas
University of Technology, New Delhi; CGPA 7.92) and an **M.Sc. in Financial Engineering** from WorldQuant University (88%).

My work sits where finance meets engineering. I work in **Python, C++ and SQL**, applying quantitative methods —
Markowitz MVO, Black-Litterman, Monte Carlo simulation — alongside machine learning such as Random Forests and deep learning.

**Highlights**
- Projects in portfolio optimization, Fama-French factor analysis and covariance denoising
- Internships at **Amul GCMMF** and **Algo8.ai**, building AI-driven defect detection with computer vision
- **1st Place**, Algo8 ML Hackathon at IIT Kanpur
- Felicitated by the **President of India** for academic excellence

I'm looking for a full-time role in **quantitative research or financial engineering** and would love to hear from teams
working on interesting problems in that space.
""")
    st.markdown("`Python` `C++` `SQL` `Portfolio optimization` `Risk modelling` `Time-series econometrics` `Machine learning` "
                "`Streamlit`")

with right:
    st.subheader("Get in touch")
    configured = backend()
    if not configured:
        st.info("The contact form is ready but mail delivery is not configured on this deployment. "
                "See `.streamlit/secrets.toml.example` (SMTP or Formspree).")
    with st.form("contact", clear_on_submit=False):
        name = st.text_input("Your name", max_chars=100)
        email = st.text_input("Your email", max_chars=254)
        subject = st.text_input("Subject", max_chars=150, placeholder="Role, collaboration, feedback…")
        message = st.text_area("Message", max_chars=5000, height=180)
        # Honeypot: hidden from humans by CSS; bots tend to fill every field.
        st.markdown("<style>div[data-testid='stTextInput']:has(input[aria-label='Website']){display:none;}</style>",
                    unsafe_allow_html=True)
        website = st.text_input("Website", key="hp_website", label_visibility="collapsed")
        consent = st.checkbox("I agree that my name and email are used only to reply to this message.")
        submitted = st.form_submit_button("Send message", width="stretch", disabled=not configured)
    if submitted:
        if not consent:
            st.error("Please tick the consent box so I can reply to you.")
        else:
            try:
                check_cooldown(st.session_state.get("contact_last_sent"))
                with st.spinner("Sending…"):
                    ok, msg = send(ContactMessage(name, email, subject, message, website))
                if ok:
                    st.session_state["contact_last_sent"] = time.time()
                    st.success(msg)
                else:
                    st.error(msg)
            except ValidationError as exc:
                st.error(str(exc))
    if str(get_secret("SHOW_DIAGNOSTICS", "")).lower() in ("1", "true", "yes"):
        with st.expander("🔧 Owner diagnostics (enabled by SHOW_DIAGNOSTICS)"):
            st.write({"backend": configured or "none"})
            if cs.LAST_ERROR["detail"]:
                st.error("Last delivery error: " + cs.LAST_ERROR["detail"])
            if st.button("Test mail connection (sends no email)"):
                ok, msg = cs.test_connection()
                (st.success if ok else st.error)(msg)
    st.caption("Messages are delivered by email and not stored by this app.")

page_assistant("developer", None)
profile_footer()
