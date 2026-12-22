"""
STEP 3 OF RAG: answer a customer's question.

    rewrite (follow-ups, flags)  ->  retrieve  ->  generate  ->  cite
    (at any step where the bot shouldn't answer, it hands off to a person instead)

The whole pipeline is answer_question() at the bottom. Read that first.
"""

import json
import re

import config
import handoff
import prompts
import search

NO_FLAGS = {"wants_human": False, "frustrated": False, "needs_action": False}
FLAG_REASONS = {"wants_human": handoff.CUSTOMER_ASKED, "frustrated": handoff.FRUSTRATED,
                "needs_action": handoff.NEEDS_ACTION}


# ---------------------------------------------------------------- Talking to OpenAI

def ask_llm(llm, system_prompt, messages, want_json=False, on_text=None):
    """Send messages to OpenAI and return the reply text.

    We store the assistant's side of the chat as "model"; OpenAI calls it "assistant".
    want_json asks for real JSON (OpenAI requires the word "JSON" in the prompt for this).
    on_text: if given, the reply is streamed and each new piece of text is passed to on_text as it arrives.
    """
    chat = [{"role": "system", "content": system_prompt}] + [
        {"role": "assistant" if m["role"] == "model" else "user", "content": m["text"]} for m in messages
    ]
    options = {"response_format": {"type": "json_object"}} if want_json else {}
    if on_text is None:
        response = llm.chat.completions.create(model=config.OPENAI_MODEL, messages=chat, **options)
        return (response.choices[0].message.content or "").strip()
    pieces = []
    for chunk in llm.chat.completions.create(model=config.OPENAI_MODEL, messages=chat, stream=True, **options):
        piece = chunk.choices[0].delta.content if chunk.choices else None
        if piece:
            pieces.append(piece)
            on_text(piece)
    return "".join(pieces).strip()


def format_passages(passages):
    """'[1] (returns_policy.md)\\n...' so the AI can cite passages by number."""
    return "\n\n".join(f"[{n}] ({p['source']})\n{p['text']}" for n, p in enumerate(passages, start=1))


class MarkerGuard:
    """Pass streamed text on, but never the NOT_IN_DOCS marker, wherever it shows up.

    The marker can arrive split across pieces ("NOT_", "IN_D", "OCS"), so the last few characters
    are held back until more text arrives. Once the marker appears, nothing more is passed on:
    the answer will become a hand-off anyway.
    """

    def __init__(self, on_text, marker=prompts.NOT_IN_DOCS):
        self.on_text, self.marker = on_text, marker
        self.text, self.sent, self.stopped = "", 0, False

    def feed(self, piece):
        self.text += piece
        if self.stopped:
            return
        if self.marker in self.text:
            self.stopped = True
            return
        safe_end = len(self.text) - (len(self.marker) - 1)   # keep back a possible start of the marker
        if safe_end > self.sent:
            self.on_text(self.text[self.sent:safe_end])
            self.sent = safe_end

    def finish(self):
        """The stream ended normally: pass on the held-back tail."""
        if not self.stopped and self.sent < len(self.text):
            self.on_text(self.text[self.sent:])
            self.sent = len(self.text)


# ---------------------------------------------------------------- Steps

def rewrite(llm, question, history):
    """One cheap call that (1) makes follow-ups standalone and (2) flags hand-off cases.

    "How long is its warranty?" searches badly; "What is the warranty on the HX-200?" searches well.
    Returns (result, note). If anything goes wrong we keep the original question: never fail on this.
    """
    fallback = {"standalone_question": question, **NO_FLAGS}
    if llm is None:
        return fallback, None
    try:
        reply = json.loads(ask_llm(llm, prompts.REWRITE_SYSTEM,
                                   history + [{"role": "user", "text": question}], want_json=True))
        rewritten = {"standalone_question": str(reply.get("standalone_question") or question)}
        rewritten.update({flag: reply.get(flag) is True for flag in NO_FLAGS})
        return rewritten, None
    except Exception as error:   # bad JSON, network problem...
        return fallback, f"rewrite skipped ({type(error).__name__})"


def generate(llm, question, passages, history, on_text=None):
    system_prompt = prompts.ANSWER_SYSTEM.format(context=format_passages(passages))
    return ask_llm(llm, system_prompt, history + [{"role": "user", "text": question}], on_text=on_text)


def cited_sources(answer, passages):
    """Sources of the passages the answer cites as [1], [2] or [1, 2]...; all of them if it cites none."""
    cited = {int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer) for n in group.split(",")}   # [1] or [1, 2]
    used = [p for n, p in enumerate(passages, start=1) if n in cited] or passages
    return list(dict.fromkeys(p["source"] for p in used))   # unique, in order


def quote_passages(passages, intro):
    return intro + "\n\n" + "\n\n".join(f"• {p['text']}" for p in passages)


def result(answer, query, sources=(), passages=(), handoff_reason=None, notes=()):
    return {"answer": answer, "sources": list(sources), "handoff": handoff_reason,
            "query": query, "passages": list(passages), "notes": list(notes)}


def hand_off(reason, query, notes, passages=()):
    return result(prompts.HANDOFF_REPLIES[reason], query, passages=passages, handoff_reason=reason, notes=notes)


# ---------------------------------------------------------------- The whole pipeline

def answer_question(question, history, clients, doc_type=None, on_text=None):
    """Answer one question. `history` = recent messages; `clients` = clients.Clients. on_text: optional callback that receives the answer as it streams (never the NOT_IN_DOCS marker)."""
    notes = []

    # 1. REWRITE follow-ups into standalone questions, and spot hand-off cases.
    rewritten, note = rewrite(clients.llm, question, history)
    notes += [note] if note else []
    query = rewritten["standalone_question"]
    if query != question:
        notes.append(f"rewritten: {query}")
    for flag, reason in FLAG_REASONS.items():
        if rewritten[flag]:
            return hand_off(reason, query, notes)

    # 2. RETRIEVE: hybrid search + rerank.
    try:
        found = search.retrieve(clients, query, doc_type=doc_type)
    except Exception as error:
        notes.append(f"search error: {type(error).__name__}")
        return hand_off(handoff.SEARCH_UNAVAILABLE, query, notes)
    notes += found.notes
    passages = found.passages

    # 3. Nothing good enough? Only rerank scores can say so (RRF scores are positions, not similarity).
    if not passages or (found.reranked and passages[0]["score"] < config.MIN_SCORE):
        return hand_off(handoff.NO_RELEVANT_DOCS, query, notes, passages)

    all_sources = list(dict.fromkeys(p["source"] for p in passages))
    if clients.llm is None:   # offline mode: show the passages themselves
        return result(quote_passages(passages, prompts.OFFLINE_INTRO), query, all_sources, passages, notes=notes)

    # 4. GENERATE the answer, with citations (streamed to on_text if the caller wants it).
    guard = MarkerGuard(on_text) if on_text else None
    try:
        answer = generate(clients.llm, query, passages, history, on_text=guard.feed if guard else None)
    except Exception as error:
        notes.append(f"AI error: {type(error).__name__}")
        return result(quote_passages(passages, prompts.AI_FAILED_INTRO), query, all_sources, passages, notes=notes)

    # 5. The AI read the passages and found no answer? Hand off rather than guess.
    if prompts.NOT_IN_DOCS in answer:
        return hand_off(handoff.NOT_IN_DOCS, query, notes, passages)
    if guard:
        guard.finish()
    return result(answer, query, cited_sources(answer, passages), passages, notes=notes)
