"""
Conversation memory for the terminal chat, so follow-ups make sense:

    You: Tell me about the HX-200 tent.
    Bot: ...
    You: How long is its warranty?      <- "its" = the HX-200; rag.rewrite() uses this history

Saved to chat_history.json as [{"role": "user", "text": ...}, {"role": "model", "text": ...}, ...].
(The web app keeps each visitor's history in their browser session instead.)
"""

import json

import config


def load_history(path=None):
    """The saved conversation, or [] if there is none (or the file is broken)."""
    path = path or config.HISTORY_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def save_history(history, path=None):
    path = path or config.HISTORY_FILE
    history = history[-config.MAX_SAVED_MESSAGES:]   # forget the oldest messages
    # Write a temporary file, then swap it in: a crash mid-write can't leave half a file.
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(history, indent=2), encoding="utf-8")
    temp.replace(path)
    return history


def add_turn(history, question, answer, path=None):
    """Append one question + answer, save, and return the updated history."""
    history = history + [{"role": "user", "text": question}, {"role": "model", "text": answer}]
    return save_history(history, path)


def recent(history):
    """Only the last few messages go to the AI: enough context, cheap to send."""
    return history[-config.HISTORY_WINDOW:]


def clear_history(path=None):
    (path or config.HISTORY_FILE).unlink(missing_ok=True)
    return []
