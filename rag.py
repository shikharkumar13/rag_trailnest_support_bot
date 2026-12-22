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

def ask_llm(llm, system_prompt, messages, want_json=False):
    """Send messages to OpenAI and return the reply text.

    We store the assistant's side of the chat as "model"; OpenAI calls it "assistant".
    want_json asks for real JSON (OpenAI requires the word "JSON" in the prompt for this).
    """
    chat = [{"role": "system", "content": system_prompt}] + [
        {"role": "assistant" if m["role"] == "model" else "user", "content": m["text"]} for m in messages
    ]
    options = {"response_format": {"type": "json_object"}} if want_json else {}
    response = llm.chat.completions.create(model=config.OPENAI_MODEL, messages=chat, **options)
    return (response.choices[0].message.content or "").strip()


def format_passages(passages):
    """'[1] (returns_policy.md)\\n...' so the AI can cite passages by number."""
    return "\n\n".join(f"[{n}] ({p['source']})\n{p['text']}" for n, p in enumerate(passages, start=1))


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


def generate(llm, question, passages, history):
    system_prompt = prompts.ANSWER_SYSTEM.format(context=format_passages(passages))
    return ask_llm(llm, system_prompt, history + [{"role": "user", "text": question}])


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

def answer_question(question, history, clients, doc_type=None):
    """Answer one question. `history` = recent messages; `clients` = clients.Clients."""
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

    # 4. GENERATE the answer, with citations.
    try:
        answer = generate(clients.llm, query, passages, history)
    except Exception as error:
        notes.append(f"AI error: {type(error).__name__}")
        return result(quote_passages(passages, prompts.AI_FAILED_INTRO), query, all_sources, passages, notes=notes)

    # 5. The AI read the passages and found no answer? Hand off rather than guess.
    if prompts.NOT_IN_DOCS in answer:
        return hand_off(handoff.NOT_IN_DOCS, query, notes, passages)
    return result(answer, query, cited_sources(answer, passages), passages, notes=notes)
