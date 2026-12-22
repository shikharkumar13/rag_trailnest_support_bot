"""
TrailNest support bot in the terminal.

    python main.py

Each question goes through:
    safety check -> rewrite -> hybrid search -> rerank -> answer (or hand off) -> safety check -> remember

Commands while chatting:  /clear  (forget the conversation)   quit  (exit)
"""

import sys

import config
import handoff
import memory
import prompts
import safety
import search
from clients import SetupError, connect
from ingest import data_changed
from rag import answer_question


def ask_email():
    while True:
        try:
            email = input("  Your email, so a person can reply (Enter to skip): ").strip()
        except (EOFError, KeyboardInterrupt):   # closed stdin or Ctrl+C: treat as "skip"
            return None
        if not email:
            return None
        if safety.looks_like_email(email):
            return email
        print("  That doesn't look like an email address.")


def ask_feedback(question, answer, sources):
    try:
        rating = input("  Was this helpful? (y/n, Enter to skip): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return
    if rating in ("y", "n"):
        handoff.log_feedback(question, answer, sources, "up" if rating == "y" else "down")


def handle_question(question, history, clients):
    """Run one question through the pipeline. Returns the updated history."""
    check = safety.check_question(question)          # 1. check BEFORE spending any work
    for note in check.notes:
        print(f"  [safety] {note}")
    if not check.allowed:
        return history

    result = answer_question(check.text, memory.recent(history), clients)   # 2. the RAG pipeline
    answer = safety.check_answer(result["answer"])   # 3. check BEFORE showing

    print(f"\nBot: {answer}")
    if result["sources"]:
        print("\n  Sources: " + "; ".join(result["sources"]))
    for note in result["notes"]:
        print(f"  [debug] {note}")
    if warning := search.rerank_warning():
        print(f"  Note: {warning}")

    history = memory.add_turn(history, check.text, answer)   # 4. remember (no email in here)
    if result["handoff"]:
        print(f"\n  {prompts.HANDOFF_FOLLOW_UP}")
        ticket_id = handoff.create_ticket(result["handoff"], history, ask_email())
        print(f"  Ticket {ticket_id} created.")
    else:
        ask_feedback(check.text, answer, result["sources"])
    return history


def main():
    try:
        clients = connect()
    except SetupError as error:
        sys.exit(str(error))
    if data_changed():
        print("Note: files in data/ changed since the last upload. Run  python ingest.py  to update the index.")

    mode = (f"AI mode (OpenAI: {config.OPENAI_MODEL})" if clients.llm
            else "Offline mode (no OPENAI_API_KEY): answers are the matching passages")
    print("=" * 64)
    print(" TrailNest Support: ask about orders, returns, shipping, warranty, products")
    print(f" {mode}")
    print(" Commands: /clear = forget conversation, quit = exit")
    print("=" * 64)

    history = memory.load_history()
    if history:
        print(f"(Resumed a previous conversation: {len(history)} messages. Type /clear to start fresh.)")

    while True:
        try:
            question = input("\nYou: ").strip()
        except EOFError:
            print("\nBye!")
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit"}:
            print("Bye!")
            break
        if question.lower() == "/clear":
            history = memory.clear_history()
            print("Conversation cleared.")
            continue
        history = handle_question(question, history, clients)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBye!")
