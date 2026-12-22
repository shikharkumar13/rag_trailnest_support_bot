import clients
import config
from clients import Clients
from streamlit.testing.v1 import AppTest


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
