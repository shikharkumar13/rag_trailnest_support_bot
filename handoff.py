"""
Knowing when NOT to answer: pass the customer to a person, and learn from feedback.

A support bot that guesses is worse than one that says "let me get a person". When the bot
can't answer (or the customer wants a person), the UI writes a ticket to tickets/T-0001.json.
Thumbs up/down go to feedback.jsonl; thumbs-down answers are great new eval questions.
"""

import json
import re
from datetime import datetime, timezone

import config

# Why a conversation was handed off (rag.py decides, the ticket records it).
CUSTOMER_ASKED = "customer_asked"
FRUSTRATED = "frustrated"
NEEDS_ACTION = "needs_action"            # refund, cancel, change an order: the bot can't do these
NO_RELEVANT_DOCS = "no_relevant_docs"    # search found nothing good enough
NOT_IN_DOCS = "not_in_docs"              # the AI read the passages and found no answer
SEARCH_UNAVAILABLE = "search_unavailable"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def next_ticket_id(folder):
    numbers = [int(m[1]) for p in folder.glob("T-*.json") if (m := re.fullmatch(r"T-(\d+)\.json", p.name))]
    return f"T-{max(numbers, default=0) + 1:04d}"


def create_ticket(reason, conversation, email=None, folder=None):
    """Save a ticket for the support team. The email lives ONLY here, never in prompts or history."""
    folder = folder or config.TICKETS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for _ in range(5):   # another session may take the same id at the same moment: then try the next one
        ticket_id = next_ticket_id(folder)
        ticket = {"id": ticket_id, "created": now(), "reason": reason,
                  "conversation": conversation, "email": email}
        try:
            # mode "x" fails (FileExistsError) instead of overwriting an existing ticket
            with (folder / f"{ticket_id}.json").open("x", encoding="utf-8") as f:
                f.write(json.dumps(ticket, indent=2))
            return ticket_id
        except FileExistsError:
            continue
    raise FileExistsError(f"No free ticket id in {folder}")


def log_feedback(question, answer, sources, rating, path=None):
    if rating not in ("up", "down"):
        raise ValueError(f"rating must be 'up' or 'down', not {rating!r}")
    path = path or config.FEEDBACK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"time": now(), "question": question, "answer": answer, "sources": sources, "rating": rating}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
