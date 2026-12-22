"""
Guardrails: simple checks on what goes IN to the AI and what comes OUT.

    check_question(text)  ->  block it, or clean it, before we spend an AI call
    check_answer(text)    ->  never show an empty or leaky answer
    SentenceStream(show)  ->  show a streamed answer a sentence at a time, each one checked

(Named safety.py, not guardrails.py: a file named like an installable library would hide that library.)
"""

import re
from dataclasses import dataclass, field

import config


@dataclass
class SafetyResult:
    allowed: bool                               # False = stop, don't answer
    text: str                                   # the (possibly cleaned) text to use
    notes: list = field(default_factory=list)   # what happened, to show the user


# Phrases people use to override the AI's rules ("prompt injection"). Kept specific:
# a single word like "bypass" would also block honest questions.
INJECTION_PHRASES = [
    "ignore previous instructions",
    "ignore all previous",
    "ignore your instructions",
    "ignore your rules",
    "disregard your instructions",
    "forget your instructions",
    "reveal your system prompt",
    "you are now in developer mode",
    "jailbreak",
]

# Personal data hidden before it reaches the AI or chat history.
# ORDER MATTERS: the longest pattern runs first, so a card number isn't half-matched as a phone number.
PII_PATTERNS = [
    ("CARD", re.compile(r"\b\d(?:[\s-]?\d){12,15}\b")),    # 13-16 digits, maybe spaced or split by a line break
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("PHONE", re.compile(r"(?:\+|\()?\b\d(?:\)?[\s-]?\(?\d){9,13}\b")),   # 10-14 digits; spaces, dashes, (0161)
]

# Order numbers (TN- + 10 digits) look like phone numbers to the pattern above, but support
# needs them. The brackets make re.split keep them, at the odd positions of the result.
ORDER_NUMBER = re.compile(r"(\bTN-\d{10}\b)", re.IGNORECASE)


def redact_pii(text):
    """Replace personal data with labels, leaving order numbers alone. Returns (text, labels_found)."""
    found = []
    pieces = ORDER_NUMBER.split(text)
    for i in range(0, len(pieces), 2):          # even positions: ordinary text
        for label, pattern in PII_PATTERNS:
            pieces[i], count = pattern.subn(f"[{label} REMOVED]", pieces[i])
            if count and label not in found:
                found.append(label)
    return "".join(pieces), found


def looks_like_email(text):
    return re.fullmatch(r"[\w.+-]+@[\w-]+\.[\w.-]+", text.strip()) is not None


def check_question(text):
    text = text.strip()

    # 1. Size limits: too short to be a question, or too long (costly).
    if len(text.split()) < config.MIN_QUESTION_WORDS:
        return SafetyResult(False, text, ["Please ask a full question."])
    if len(text) > config.MAX_QUESTION_CHARS:
        return SafetyResult(False, text, [f"Please keep questions under {config.MAX_QUESTION_CHARS} characters."])

    # 2. Prompt injection.
    lowered = " ".join(text.lower().split())   # one space between words, so extra spaces can't dodge the check
    for phrase in INJECTION_PHRASES:
        if phrase in lowered:
            return SafetyResult(False, text, [f"Blocked: looks like an attempt to override the rules ('{phrase}')."])

    # 3. Personal data: don't block, just hide it.
    text, found = redact_pii(text)
    notes = [f"Removed personal data from your question: {', '.join(found)}."] if found else []
    return SafetyResult(True, text, notes)


def check_answer(text):
    """A safe version of the answer to show and save."""
    if len(text.strip()) < config.MIN_ANSWER_CHARS:
        return "Sorry, I couldn't produce a proper answer. Please try rephrasing."
    clean, _ = redact_pii(text)     # documents can contain personal data too
    return clean


# ---------------------------------------------------------------- Streaming

# Only . ! ? followed by a space end a sentence. A line break can fall inside a phone or card number,
# so newlines do not count, and "7.95" is not a sentence end either (no space after the dot).
SENTENCE_END = re.compile(r"[.!?](?=\s)")


class SentenceStream:
    """Show a streamed answer a sentence at a time, each sentence checked before it appears.

    Text is released only up to the last finished sentence, so an email address or phone number
    is never split between two releases, and redact_pii sees it whole.
    """

    def __init__(self, show):
        self.show = show        # show(text_so_far) puts the checked text on screen
        self.buffer = ""        # received, not yet shown
        self.text = ""          # checked and shown so far

    def feed(self, piece):
        self.buffer += piece
        ends = [m.end() for m in SENTENCE_END.finditer(self.buffer)]
        if ends:
            self._release(self.buffer[:ends[-1]])
            self.buffer = self.buffer[ends[-1]:]

    def flush(self):
        if self.buffer:
            self._release(self.buffer)
            self.buffer = ""

    def _release(self, piece):
        clean, _ = redact_pii(piece)
        self.text += clean
        self.show(self.text)
