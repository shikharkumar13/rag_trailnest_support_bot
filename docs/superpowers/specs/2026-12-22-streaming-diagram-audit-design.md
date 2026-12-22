# Streaming answers, "how it works" diagram, and audit fixes: design

> **As built:** a line break does not end a streamed sentence (only `.`, `!` or `?` followed by a space), so
> numbers are always checked whole. The CARD pattern also accepts whitespace between groups. The reranker pause
> is a 10-minute cool-down, not the rest of the session. OpenAI calls use `max_retries=2, timeout=20`.

Date: 2026-12-22. Status: approved by the user in conversation (design, audit scope, MIT licence, noreply email).
Builds on `2026-12-22-shop-support-bot-design.md`. That spec listed streaming as out of scope; this one adds it.

## 1. Goals

1. The Streamlit app streams answers **sentence by sentence**, and nothing unchecked ever reaches the screen.
2. A short Mermaid "How it works" diagram in the README replaces the ASCII sketch.
3. Fix the audit's Important findings and a chosen set of Minor ones (section 5).

Out of scope: streaming in `main.py` and the evals (they keep the non-streaming path); auth or rate limiting for
a deployed app (documented as a limit instead); rewriting git history.

## 2. Streaming design

### 2.1 `rag.py`

- `answer_question(question, history, clients, doc_type=None, on_text=None)`. Without `on_text`, behaviour and
  result are exactly as today. With `on_text`, and only on the path that calls the AI for an answer:
  - `ask_llm(..., stream=True)` calls `llm.chat.completions.create(..., stream=True)` and reads
    `chunk.choices[0].delta.content` from each chunk (an empty or missing `choices` is skipped).
  - **Marker guard:** text passes through a small guard before `on_text`. It holds back the last
    `len(NOT_IN_DOCS) - 1` characters until more text arrives, and stops forwarding for good once the
    collected text contains `NOT_IN_DOCS`. So the marker never reaches `on_text`, even when it is split across
    chunks or appears mid-answer. At the end of a normal stream the held-back tail is forwarded.
  - The full collected text then goes through the existing steps (`NOT_IN_DOCS` check, `cited_sources`), and the
    same result dict is returned.
  - If the stream raises partway, the existing AI-failed fallback (quote the passages) is returned with an
    `AI error: <Type>` note. The caller replaces whatever partial text it showed.
- Hand-offs, offline mode and the AI-failed path never call `on_text`.

### 2.2 `safety.py`: `SentenceStream`

```python
stream = SentenceStream(show)   # show(text_so_far) is called with checked text only
stream.feed(chunk)              # buffers; releases each complete sentence after redact_pii
stream.flush()                  # releases the rest (also redacted)
stream.text                     # everything released so far
```

- A sentence is complete at `.`, `!`, `?` or a newline, followed by whitespace. Text is released up to the
  last such boundary, so an email address or phone number is never split across two releases.
- Each released piece goes through `redact_pii`, the same function `check_answer` uses.

### 2.3 `app.py`

- The user's question is shown right away. In the assistant bubble, an `st.empty()` placeholder shows
  `stream.text + " ▌"` on each release. A spinner covers the search until the first text.
- When `answer_question` returns: `flush()`, then save the final message exactly as today
  (`check_answer(result["answer"])`, sources, notes, hand-off) and `st.rerun()`. The streamed text is
  replaced by the final, fully checked message with sources and 👍/👎.

### 2.4 Tests

- `FakeLLM` gains streaming: with `stream=True` it returns chunk objects with `.choices[0].delta.content`,
  split into several pieces. An option makes it raise partway.
- Tests cover:
  - streamed text joins to the same answer and result as the non-streamed call
  - `NOT_IN_DOCS` at the start, in the middle, and split across chunks is never passed to `on_text`
  - a failure mid-stream returns the AI-failed fallback
  - `SentenceStream` releases only whole sentences, redacts PII, and `flush` releases the rest
  - an AppTest that a streamed question ends as one final checked message with sources

## 3. README "How it works" diagram

A Mermaid `flowchart` replaces the ASCII sketch at the top of the README. GitHub draws it, and it still
reads as text. It has about 15 nodes in two parts:

- **Once:** `data/` → chunk + metadata → one Pinecone index (Pinecone embeds the text).
- **Each question:** safety check → rewrite (follow-ups, flags) → hybrid search (keyword + meaning, RRF) →
  rerank → good enough? → stream the answer with citations, checked sentence by sentence → 👍/👎.
- **Hand-off branches to "ticket for a person":** asked for a person, frustrated or needs an action (from the
  rewrite), search down, score too low, and the AI says not in the docs.

Under it go four or five one-line captions saying which file does each step.

## 4. Error handling summary

| Situation | Behaviour |
|---|---|
| OpenAI key wrong or revoked | `SetupError` at start-up with a clear message (5.1) |
| OpenAI stalls | 30 s timeout, then the existing fallback |
| Stream breaks partway | quoted-passages fallback replaces the partial text |
| Rerank quota used up | later reranks are skipped for the session, and a visible warning is shown (5.4) |
| Two hand-offs at once | the second gets the next free id instead of crashing (5.3) |

## 5. Audit fixes in scope

1. **Bad OpenAI key:** `clients.connect()` makes one free call, `llm.models.retrieve(config.OPENAI_MODEL)`.
   `AuthenticationError` → `SetupError("OpenAI rejected OPENAI_API_KEY ...")`. `NotFoundError` →
   `SetupError` naming the model. Any other error (for example, network) is ignored, and later calls fall back
   as today.
2. **Timeouts:** `OpenAI(..., timeout=30)` in `clients.py` and `evals/basic.py`; `AsyncOpenAI(..., timeout=60)`
   in `evals/ragas_eval.py`.
3. **Ticket race:** `create_ticket` retries with the next id on `FileExistsError` (up to 5 tries). Test: a taken
   id still produces a ticket.
4. **Rerank quota:** when a rerank error looks like a quota or rate limit (HTTP status 429, or "quota" or
   "limit" in the message), set a module-level reason in `search.py` and skip reranking for the rest of the
   process. `app.py` shows `st.warning` in the sidebar, and `main.py` prints it once. Tests cover the skip and
   the warning text.
5. **Dependency bounds:** upper bounds on tested majors, e.g. `pinecone>=11.1,<12`, `openai>=3,<4`,
   `streamlit>=1.40,<2`, `pypdf>=5,<8`, `langchain-text-splitters>=0.3,<2`. Run `pip-audit` once and report.
6. **LICENSE:** MIT, plus a "License" line in the README.
7. **Deploy safety:** add `.streamlit/config.toml` with `client.showErrorDetails = false`,
   `browser.gatherUsageStats = false` and `server.headless = true`. Add a README note: a local demo only; add
   auth and rate limits before deploying. Tickets and feedback hold customer data.
8. **PII notes stay visible:** keep the safety notes on the user message and render them in `show_message`.
9. **Phone redaction gaps:** allow bracketed area codes such as `(0161) 496 0000`. Add tests for that, and
   for `TN-` plus 10 digits still kept. Add a README note on what is not redacted (names, addresses,
   postcodes).
10. **Tests never use the real `.env`:** add an autouse fixture in `tests/conftest.py` that blanks
    `config.PINECONE_API_KEY` and `config.OPENAI_API_KEY`.
11. **.gitignore:** add `.superpowers/`, `.DS_Store`, `.env.*` with `!.env.example`, `.streamlit/secrets.toml`,
    `venv/`, `.idea/`, `.vscode/`.
12. **Windows setup line** in the README Quick start.
13. **Historical docs:** a one-line header on the first spec and the first plan saying they are historical
    design notes and the code is the source of truth. Mark streaming as now in scope.

Already done: future commits use the GitHub noreply email (repo-local `git config`).

## 6. Success criteria

- `pytest -q` passes with and without keys, and the new tests cover sections 2.4 and 5.
- A live run in the browser streams sentence by sentence. The final message matches today's format, and
  `NOT_IN_DOCS` never appears on screen.
- The README diagram renders on GitHub.
- A wrong OpenAI key gives a clear start-up error in both the web app and the terminal chat.
