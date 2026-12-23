import builtins
import json

import config
import main
from clients import Clients
from fakes import FakeDoc, FakeIndex, FakeLLM, FakePinecone, rewrite_reply


def use_tmp_files_and_inputs(monkeypatch, tmp_path, inputs):
    monkeypatch.setattr(config, "HISTORY_FILE", tmp_path / "h.json")
    monkeypatch.setattr(config, "TICKETS_DIR", tmp_path / "tickets")
    monkeypatch.setattr(config, "FEEDBACK_FILE", tmp_path / "f.jsonl")
    answers = iter(inputs)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(answers))


def test_hand_off_creates_a_ticket_and_the_email_never_reaches_the_ai(monkeypatch, tmp_path):
    use_tmp_files_and_inputs(monkeypatch, tmp_path, ["jo@example.com"])
    llm = FakeLLM(rewrite_reply("I want to talk to a person", wants_human=True))
    history = main.handle_question("I want to talk to a person", [], Clients(FakePinecone(), FakeIndex(), llm))
    ticket = json.loads((tmp_path / "tickets" / "T-0001.json").read_text())
    assert ticket["email"] == "jo@example.com" and ticket["reason"] == "customer_asked"
    assert len(history) == 2 and "jo@example.com" not in json.dumps(history)
    assert "jo@example.com" not in json.dumps(llm.calls)


def test_answer_feedback_is_logged(monkeypatch, tmp_path):
    use_tmp_files_and_inputs(monkeypatch, tmp_path, ["n"])
    match = FakeDoc("id1", 0.02, chunk_text="30 days", source="returns_policy.md", section="s",
                    doc_type="policy", sku="")
    llm = FakeLLM(rewrite_reply("How long do I have to return?"), "30 days [1].")
    main.handle_question("How long do I have to return?", [], Clients(FakePinecone([(0, 0.9)]), FakeIndex([match]), llm))
    line = json.loads((tmp_path / "f.jsonl").read_text())
    assert line["rating"] == "down" and line["sources"] == ["returns_policy.md"]


def test_blocked_question_changes_nothing(monkeypatch, tmp_path):
    use_tmp_files_and_inputs(monkeypatch, tmp_path, [])
    assert main.handle_question("hi", [], None) == []


def raise_eof(prompt=""):
    raise EOFError


def test_closed_stdin_skips_the_email_and_the_feedback(monkeypatch):
    monkeypatch.setattr(builtins, "input", raise_eof)
    assert main.ask_email() is None
    main.ask_feedback("q", "a", [])   # must not raise


def test_ctrl_c_at_the_email_prompt_skips_it(monkeypatch):
    def interrupt(prompt=""):
        raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "input", interrupt)
    assert main.ask_email() is None


def test_a_follow_up_sends_the_earlier_messages_to_the_ai(monkeypatch, tmp_path):
    use_tmp_files_and_inputs(monkeypatch, tmp_path, ["", ""])
    match = FakeDoc("id1", 0.02, chunk_text="2 years", source="warranty.md", section="s", doc_type="policy", sku="")
    llm = FakeLLM(rewrite_reply("Tell me about the HX-200"), "It is a tent [1].",
                  rewrite_reply("How long is the HX-200 warranty?"), "2 years [1].")
    connections = Clients(FakePinecone([(0, 0.9)]), FakeIndex([match]), llm)
    history = main.handle_question("Tell me about the HX-200", [], connections)
    history = main.handle_question("How long is its warranty?", history, connections)
    assert "It is a tent [1]." in json.dumps(llm.calls[2]["messages"])   # the second rewrite sees the first answer
    assert len(history) == 4
