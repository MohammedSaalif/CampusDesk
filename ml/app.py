"""Streamlit entry point. Serve the same tested, self-contained UI as the offline copy."""

from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="CampusDesk | Campus Helpdesk AI", page_icon="🎓", layout="wide"
)
page = Path(__file__).resolve().parents[1] / "public" / "index.html"
if not page.is_file():
    st.error(
        "Missing public/index.html. Restore the repository layout before running the app."
    )
    st.stop()

st.markdown(
    """
<style>
[data-testid="stHeader"] {display:none}
[data-testid="stMainBlockContainer"] {padding:0!important;max-width:none!important}
.stApp {background:#f5f7fc}
iframe {border:0;display:block}
</style>
""",
    unsafe_allow_html=True,
)

# Only embed the bundled, developer-authored page. Never embed submitted text as HTML.
if hasattr(st, "iframe"):
    st.iframe(page, height="content", alt="CampusDesk ticket analyzer")
else:
    import streamlit.components.v1 as components

    components.html(page.read_text(encoding="utf-8"), height=960, scrolling=True)
