import json

import config
import handoff


def test_ticket_ids_count_up(tmp_path):
    first = handoff.create_ticket(handoff.NOT_IN_DOCS, [], None, tmp_path)
    second = handoff.create_ticket(handoff.NOT_IN_DOCS, [], None, tmp_path)
    assert (first, second) == ("T-0001", "T-0002")


def test_numbering_continues_after_existing_tickets(tmp_path):
    (tmp_path / "T-0007.json").write_text("{}")
    assert handoff.next_ticket_id(tmp_path) == "T-0008"


def test_ticket_holds_reason_conversation_and_email(tmp_path):
    ticket_id = handoff.create_ticket(handoff.CUSTOMER_ASKED, [{"role": "user", "text": "a person please"}],
                                      "jo@example.com", tmp_path)
    ticket = json.loads((tmp_path / f"{ticket_id}.json").read_text())
    assert ticket["id"] == ticket_id and ticket["reason"] == "customer_asked"
    assert ticket["email"] == "jo@example.com" and ticket["conversation"][0]["text"] == "a person please"
    assert ticket["created"]


def test_default_folder_is_read_at_call_time(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TICKETS_DIR", tmp_path / "tickets")
    handoff.create_ticket(handoff.FRUSTRATED, [])
    assert (tmp_path / "tickets" / "T-0001.json").exists()


def test_feedback_is_appended_one_line_per_rating(tmp_path):
    path = tmp_path / "f.jsonl"
    handoff.log_feedback("q1", "a1", ["faq.md"], "up", path)
    handoff.log_feedback("q2", "a2", [], "down", path)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["rating"] for line in lines] == ["up", "down"] and lines[0]["sources"] == ["faq.md"]


def test_feedback_rating_must_be_up_or_down(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        handoff.log_feedback("q", "a", [], "meh", tmp_path / "f.jsonl")


def test_feedback_creates_its_folder(tmp_path):
    path = tmp_path / "new" / "f.jsonl"
    handoff.log_feedback("q", "a", [], "up", path)
    assert json.loads(path.read_text())["rating"] == "up"


def test_a_ticket_id_collision_never_overwrites(tmp_path, monkeypatch):
    (tmp_path / "T-0001.json").write_text("old")
    monkeypatch.setattr(handoff, "next_ticket_id", lambda folder: "T-0001")
    import pytest
    with pytest.raises(FileExistsError):
        handoff.create_ticket(handoff.NOT_IN_DOCS, [], None, tmp_path)
    assert (tmp_path / "T-0001.json").read_text() == "old"


def test_every_hand_off_reason_has_a_reply():
    import prompts
    reasons = {v for k, v in vars(handoff).items() if k.isupper() and isinstance(v, str)}
    assert reasons == set(prompts.HANDOFF_REPLIES)


def test_a_taken_ticket_id_moves_on_to_the_next_free_one(tmp_path, monkeypatch):
    (tmp_path / "T-0001.json").write_text("someone else's ticket")
    ids = iter(["T-0001", "T-0002"])            # the first id was grabbed by another session
    monkeypatch.setattr(handoff, "next_ticket_id", lambda folder: next(ids))
    assert handoff.create_ticket(handoff.NOT_IN_DOCS, [], None, tmp_path) == "T-0002"
    assert (tmp_path / "T-0001.json").read_text() == "someone else's ticket"
