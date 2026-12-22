import clients
import pytest
import streamlit as st
import config
from clients import Clients
from streamlit.testing.v1 import AppTest


@pytest.fixture(autouse=True)
def fresh_client_cache():
    st.cache_resource.clear()   # app.get_clients() is cached across AppTests: keep tests independent
    yield
    st.cache_resource.clear()


def test_each_answer_gets_its_own_feedback_key(monkeypatch, tmp_path):
    monkeypatch.setattr(clients, "connect", lambda: Clients(None, None, None))
    monkeypatch.setattr(config, "FEEDBACK_FILE", tmp_path / "f.jsonl")
    app = AppTest.from_file(str(config.HERE / "app.py"))
    app.session_state["messages"] = [
        {"role": "user", "text": "q"},
        {"role": "model", "text": "a", "question": "q", "id": "abc"},   # new style: has an id
        {"role": "model", "text": "old", "question": "q"},             # old style: no id
    ]
    app.run()
    assert not app.exception
    keys = [e.key for e in app.get("feedback")]
    assert "feedback-abc" in keys and all(k.startswith("feedback-") for k in keys) and len(set(keys)) == 2


from fakes import FakeDoc, FakeIndex, FakeLLM, FakePinecone, rewrite_reply

QUESTION = "How long do I have to return a tent?"


def fake_clients(*llm_replies):
    doc = FakeDoc("id1", 0.02, chunk_text="Return within 30 days.", source="returns_policy.md",
                  section="Return window", doc_type="policy", sku="")
    return Clients(FakePinecone([(0, 0.9)]), FakeIndex([doc]), FakeLLM(*llm_replies))


def run_question(monkeypatch, tmp_path, question, *llm_replies):
    monkeypatch.setattr(clients, "connect", lambda: fake_clients(*llm_replies))
    monkeypatch.setattr(config, "FEEDBACK_FILE", tmp_path / "f.jsonl")
    monkeypatch.setattr(config, "TICKETS_DIR", tmp_path / "tickets")
    app = AppTest.from_file(str(config.HERE / "app.py"), default_timeout=30).run()
    app.chat_input[0].set_value(question).run()
    return app


def test_a_streamed_answer_ends_as_one_checked_message_with_sources(monkeypatch, tmp_path):
    app = run_question(monkeypatch, tmp_path, QUESTION,
                       rewrite_reply(QUESTION), "You can return it within 30 days [1]. Thanks for asking.")
    assert not app.exception
    final = app.chat_message[-1]
    assert final.markdown[0].value == "You can return it within 30 days [1]. Thanks for asking."
    assert "▌" not in final.markdown[0].value
    assert any("returns_policy.md" in c.value for c in app.caption)


def test_the_personal_data_note_stays_on_screen(monkeypatch, tmp_path):
    question = "My email is jo@example.com, how long do I have to return a tent?"
    app = run_question(monkeypatch, tmp_path, question, rewrite_reply(QUESTION), "30 days [1].")
    assert any("Removed personal data" in i.value for i in app.info)
    assert all("jo@example.com" not in m.markdown[0].value for m in app.chat_message)
