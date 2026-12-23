"""
TrailNest support bot in the browser.

    python -m streamlit run app.py      (http://localhost:8501)

Same pipeline as main.py. Differences: each visitor's conversation lives in their own browser
session (st.session_state), there's a doc-type filter in the sidebar, and feedback is a 👍/👎 button.
"""

import time
import uuid

import streamlit as st

st.set_page_config(page_title="TrailNest Support", page_icon="🏕️")

import access  # noqa: E402  (st.set_page_config must run first)
import config  # noqa: E402
import handoff  # noqa: E402
import prompts  # noqa: E402
import safety  # noqa: E402
import search  # noqa: E402
from clients import SetupError, connect  # noqa: E402
from rag import answer_question  # noqa: E402

DOC_TYPES = {"Everything": None, "Products": "product", "Policies": "policy", "Manuals": "manual", "FAQ": "faq"}


@st.cache_resource(show_spinner="Connecting to Pinecone...")
def get_clients():
    return connect()


def require_password():
    """Stop the page here until the visitor has typed the shared password."""
    if st.session_state.get("logged_in"):
        return
    if not config.APP_PASSWORD:
        if config.ON_RAILWAY:      # a forgotten variable must not leave a public app open
            st.error("This app is locked: set the APP_PASSWORD variable in Railway, then redeploy.")
            st.stop()
        return
    st.title("🏕️ TrailNest Support")
    with st.form("login"):
        typed = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in")
    if submitted:
        if access.password_matches(typed):
            st.session_state.logged_in = True
            st.rerun()
        time.sleep(access.WRONG_PASSWORD_DELAY)
        st.error("Wrong password.")
    st.stop()


def limit_reached():
    """Count this question. Returns a message for the visitor if a limit is used up, else None."""
    asked = st.session_state.get("questions_asked", 0)
    if asked >= config.SESSION_QUESTION_LIMIT:
        return f"You've reached the limit of {config.SESSION_QUESTION_LIMIT} questions for this session."
    if not access.DAILY.take(config.DAILY_QUESTION_LIMIT):
        return "The bot has answered all the questions it can today. Please try again tomorrow."
    st.session_state.questions_asked = asked + 1
    return None


def history_for_ai():
    return [{"role": m["role"], "text": m["text"]} for m in st.session_state.messages][-config.HISTORY_WINDOW:]


def show_message(message, show_debug):
    with st.chat_message("assistant" if message["role"] == "model" else "user"):
        st.markdown(message["text"])
        if message["role"] == "user" and message.get("notes"):
            st.info(" ".join(message["notes"]))        # e.g. "Removed personal data from your question"
        if message.get("sources"):
            st.caption("Sources: " + "; ".join(message["sources"]))
        if show_debug and message["role"] == "model" and message.get("notes"):
            st.caption(" · ".join(message["notes"]))
        if message["role"] == "model" and not message.get("handoff"):
            message.setdefault("id", uuid.uuid4().hex)   # a stable key, even after old messages are trimmed
            rating = st.feedback("thumbs", key=f"feedback-{message['id']}")    # 0 = 👎, 1 = 👍
            if rating is not None and not message.get("rated"):
                handoff.log_feedback(message["question"], message["text"], message.get("sources", []),
                                     "up" if rating == 1 else "down")
                message["rated"] = True


def handoff_form():
    with st.form("handoff"):
        st.write(prompts.HANDOFF_FOLLOW_UP)
        email = st.text_input("Your email (optional)")
        if st.form_submit_button("Send to the support team"):
            email = email.strip()
            if email and not safety.looks_like_email(email):
                st.error("That doesn't look like an email address.")
                return
            conversation = [{"role": m["role"], "text": m["text"]} for m in st.session_state.messages]
            ticket_id = handoff.create_ticket(st.session_state.pending_handoff, conversation, email or None)
            st.session_state.pending_handoff = None
            st.session_state.last_ticket = ticket_id
            st.rerun()


def handle_question(question, clients, doc_type):
    check = safety.check_question(question)
    if not check.allowed:
        for note in check.notes:
            st.warning(note)
        return
    if message := limit_reached():      # after the free safety check, before anything that costs money
        st.warning(message)
        return
    with st.chat_message("user"):
        st.markdown(check.text)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        # Streamed text appears a sentence at a time, each sentence checked first (see safety.SentenceStream).
        stream = safety.SentenceStream(lambda text: placeholder.markdown(text + " ▌"))
        with st.spinner("Searching our help documents..."):
            result = answer_question(check.text, history_for_ai(), clients, doc_type=doc_type,
                                     on_text=stream.feed)
        # A broken stream can stop mid-sentence (e.g. inside an email); show nothing unchecked.
        if not any(n.startswith("AI error") for n in result["notes"]):
            stream.flush()
    # Save the final, fully checked message; the rerun below replaces the streamed text with it.
    st.session_state.messages += [
        {"role": "user", "text": check.text, "notes": check.notes},
        {"role": "model", "text": safety.check_answer(result["answer"]), "sources": result["sources"],
         "notes": result["notes"], "handoff": result["handoff"], "question": check.text,
         "id": uuid.uuid4().hex},
    ]
    st.session_state.messages = st.session_state.messages[-config.MAX_SAVED_MESSAGES:]
    st.session_state.pending_handoff = result["handoff"]
    st.rerun()


def main():
    require_password()
    try:
        clients = get_clients()
    except SetupError as error:
        st.error(str(error))
        st.stop()
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_handoff", None)

    with st.sidebar:
        if clients.llm:
            st.success(f"AI: OpenAI ({config.OPENAI_MODEL})")
        else:
            st.warning("Offline mode (no OPENAI_API_KEY): answers are the matching passages.")
        if warning := search.rerank_warning():
            st.warning(warning)
        doc_type = DOC_TYPES[st.selectbox("Search in", list(DOC_TYPES))]
        show_debug = st.toggle("Show debug notes")
        if st.button("Clear conversation"):
            st.session_state.messages, st.session_state.pending_handoff = [], None
            st.rerun()

    st.title("🏕️ TrailNest Support")
    st.caption("Ask about orders, returns, shipping, warranty or our products.")
    for message in st.session_state.messages:
        show_message(message, show_debug)
    if st.session_state.pending_handoff:
        handoff_form()
    if ticket_id := st.session_state.pop("last_ticket", None):
        st.success(f"Ticket {ticket_id} created. A person will reply within one working day.")
    if question := st.chat_input("e.g. Can I return a used sleeping bag?"):
        handle_question(question, clients, doc_type)


main()
