# Streaming Answers, README Diagram and Audit Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stream answers sentence by sentence in the Streamlit app without ever showing unchecked text, replace the README sketch with a Mermaid "How it works" diagram, and fix the audit's chosen findings.

**Architecture:** `rag.answer_question` gains an optional `on_text` callback. A `MarkerGuard` in `rag.py` keeps the `NOT_IN_DOCS` marker off the screen. A `SentenceStream` in `safety.py` releases whole sentences after PII redaction. `app.py` shows them in a placeholder, then swaps in the final checked message. The audit fixes are small, independent changes in `clients.py`, `handoff.py`, `search.py`, `safety.py`, config files and docs.

**Tech Stack:** Python 3.12, Pinecone SDK 11.1.0, openai 3.74.x, Streamlit 1.68 (AppTest), pytest.

**Spec:** `docs/superpowers/specs/2026-12-22-streaming-diagram-audit-design.md`

## Global Constraints

- Secrets only from `.env` via `config.py`; never print, copy or commit `.env`.
- The customer's email is stored only in tickets: never in prompts, chat history, feedback or notes.
- Order numbers (`TN-` + 10 digits, any case) are never redacted.
- Nothing unchecked reaches the screen: streamed text is shown only after `safety.redact_pii`, and `NOT_IN_DOCS` is never shown.
- Without `on_text`, `answer_question` behaves and returns exactly as before (`main.py`, evals and existing tests unchanged).
- Tests need no keys and no network. Run `.venv/bin/pytest -q`. The suite must pass with and without `.env`.
- Beginner-readable code: short functions, comments that say why. Commit prefixes: `feat:`, `fix:`, `test:`, `docs:`, `chore:`, `refactor:`.
- Work on branch `feature/streaming-diagram-audit`. Never stage anything under `.superpowers/`.

## File structure

| File | Change |
|---|---|
| `tests/conftest.py` | new: autouse fixture that blanks keys and resets reranker state |
| `.gitignore`, `LICENSE`, `.streamlit/config.toml`, `requirements.txt` | hygiene, licence, deploy-safe defaults, version bounds |
| `clients.py`, `evals/basic.py`, `evals/ragas_eval.py` | OpenAI key check at start-up, timeouts |
| `handoff.py` | ticket-id retry |
| `search.py`, `app.py` (sidebar), `main.py` | reranker cool-down and visible warning |
| `safety.py` | bracketed phone numbers, `SentenceStream` |
| `rag.py`, `tests/fakes.py` | streaming `ask_llm`, `MarkerGuard`, `on_text`; fake streaming |
| `app.py` | streamed answer, PII notes kept on the user message |
| `README.md`, old spec, old plan | diagram, captions, Windows line, deploy and redaction notes, licence; historical headers |

---

### Task 1: Test guard, hygiene, licence, Streamlit config, dependency bounds

**Files:**
- Create: `tests/conftest.py`, `LICENSE`, `.streamlit/config.toml`
- Modify: `.gitignore`, `requirements.txt`

**Interfaces:**
- Consumes: `config.PINECONE_API_KEY`, `config.OPENAI_API_KEY`
- Produces: autouse fixture `no_real_keys` (Task 4 extends it to reset `search.RERANK_OFF_UNTIL`)

- [ ] **Step 1: Write `tests/conftest.py`**

```python
"""Shared test setup: every test runs as if there were no .env, so no test can reach a real service."""

import pytest

import config


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    monkeypatch.setattr(config, "PINECONE_API_KEY", "")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
```

- [ ] **Step 2: Add a test that the guard works** (append to `tests/test_config.py`)

```python
def test_tests_never_see_the_real_keys():
    assert config.PINECONE_API_KEY == "" and config.OPENAI_API_KEY == ""
```

- [ ] **Step 3: Run the suite**

Run: `.venv/bin/pytest -q`
Expected: all pass (135).

- [ ] **Step 4: Replace `.gitignore`** with:

```
# secrets
.env
.env.*
!.env.example
.streamlit/secrets.toml

# Python
.venv/
venv/
__pycache__/
.pytest_cache/
.ruff_cache/
.mypy_cache/
*.tmp

# made by the app
index_manifest.json
chat_history.json
tickets/
feedback.jsonl
evals/runs/

# editors, OS, tools
.DS_Store
.idea/
.vscode/
.superpowers/
```

- [ ] **Step 5: Create `LICENSE`** (MIT; the holder is the GitHub username, not a real name):

```
MIT License

Copyright (c) 2026 shikharkumar13

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- [ ] **Step 6: Create `.streamlit/config.toml`**

```toml
# Safe defaults for the demo app.
[client]
showErrorDetails = false      # visitors never see Python tracebacks

[browser]
gatherUsageStats = false      # no usage data sent to Streamlit

[server]
headless = true               # skips Streamlit's first-run "Email:" prompt
```

- [ ] **Step 7: Bound `requirements.txt`** to the tested major versions. Keep the comments and order; change only the version specifiers:

```
openai>=3,<4                   # writes the answers (GPT)
pinecone>=11.1,<12             # vector DB: document index, integrated embedding, RRF, rerank
langchain-text-splitters>=0.3,<2  # RecursiveCharacterTextSplitter for long sections
pypdf>=5.0,<8                  # reads text out of PDF files
python-dotenv>=1.0,<2          # loads your API keys from .env
streamlit>=1.40,<2             # the web page (app.py)
fpdf2>=2.7,<3                  # only for scripts/make_manual_pdf.py (builds the sample PDF)

pytest>=8.0,<10                # only needed to run the tests
```

Then run: `.venv/bin/pip install -r requirements.txt --dry-run 2>&1 | tail -3`
Expected: nothing to install or upgrade (the installed versions already satisfy the bounds).

- [ ] **Step 8: Run a vulnerability scan once and record the result in your report**

Run: `.venv/bin/pip install -q pip-audit && .venv/bin/pip-audit -r requirements.txt 2>&1 | tail -15`
Expected: "No known vulnerabilities found", or a list. Do not change versions because of it. Report it, and the controller will decide.

- [ ] **Step 9: Run the app headless to check the config loads**

Run: `.venv/bin/python -c "import tomllib; print(tomllib.load(open('.streamlit/config.toml','rb')))"`
Expected: the three sections print.

- [ ] **Step 10: Commit**

```bash
git add tests/conftest.py tests/test_config.py .gitignore LICENSE .streamlit/config.toml requirements.txt
git commit -m "chore: test key guard, MIT licence, safe Streamlit defaults, gitignore and version bounds"
```

---

### Task 2: Clear start-up error for a bad OpenAI key, and timeouts

**Files:**
- Modify: `clients.py`, `evals/basic.py:118`, `evals/ragas_eval.py:41`
- Test: `tests/test_clients.py`

**Interfaces:**
- Produces: `clients.check_openai(llm)` raises `SetupError` for a rejected key or unknown model; ignores other errors.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_clients.py`)

```python
import httpx
import openai
from types import SimpleNamespace


def openai_error(cls, status):
    request = httpx.Request("GET", "https://api.openai.com/v1/models/x")
    return cls("nope", response=httpx.Response(status, request=request), body=None)


def llm_whose_model_check_raises(error):
    def retrieve(model):
        raise error
    return SimpleNamespace(models=SimpleNamespace(retrieve=retrieve))


def test_a_rejected_openai_key_is_a_setup_error():
    llm = llm_whose_model_check_raises(openai_error(openai.AuthenticationError, 401))
    with pytest.raises(clients.SetupError, match="OpenAI rejected OPENAI_API_KEY"):
        clients.check_openai(llm)


def test_an_unknown_model_is_a_setup_error():
    llm = llm_whose_model_check_raises(openai_error(openai.NotFoundError, 404))
    with pytest.raises(clients.SetupError, match="OPENAI_MODEL"):
        clients.check_openai(llm)


def test_network_trouble_during_the_check_is_ignored():
    clients.check_openai(llm_whose_model_check_raises(ConnectionError("offline")))   # no exception


def test_a_good_key_passes():
    clients.check_openai(SimpleNamespace(models=SimpleNamespace(retrieve=lambda model: {"id": model})))
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/pytest tests/test_clients.py -q`
Expected: FAIL with `AttributeError: module 'clients' has no attribute 'check_openai'`.

- [ ] **Step 3: Implement in `clients.py`**

Add after `pinecone_unreachable`:

```python
def check_openai(llm):
    """One free call, so a wrong key or model name fails now with a clear message,
    instead of later as quiet "the AI could not be reached" fallbacks."""
    import openai
    try:
        llm.models.retrieve(config.OPENAI_MODEL)
    except openai.AuthenticationError as error:
        raise SetupError("OpenAI rejected OPENAI_API_KEY (wrong, expired or revoked). "
                         "Make a new key at platform.openai.com and put it in .env.") from error
    except openai.NotFoundError as error:
        raise SetupError(f"OpenAI has no model {config.OPENAI_MODEL!r} for this key. "
                         "Check OPENAI_MODEL in config.py.") from error
    except Exception:
        pass   # network trouble and the like: later calls fall back as usual
```

Replace the OpenAI block in `connect()` with:

```python
    llm = None
    if config.OPENAI_API_KEY:
        from openai import OpenAI
        # max_retries: rate limits and busy servers are often gone a moment later.
        # timeout: never leave the customer waiting minutes for a stalled request.
        llm = OpenAI(api_key=config.OPENAI_API_KEY, max_retries=3, timeout=30)
        check_openai(llm)
```

- [ ] **Step 4: Add timeouts to the eval clients**

`evals/basic.py:118` → `llm = OpenAI(api_key=config.OPENAI_API_KEY, max_retries=3, timeout=30)`
`evals/ragas_eval.py:41` → `client = AsyncOpenAI(api_key=config.OPENAI_API_KEY, timeout=60)`

- [ ] **Step 5: Run the tests**

Run: `.venv/bin/pytest -q`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add clients.py evals/basic.py evals/ragas_eval.py tests/test_clients.py
git commit -m "fix: clear start-up error for a rejected OpenAI key or model, and request timeouts"
```

---

### Task 3: Two hand-offs at once never lose a ticket

**Files:**
- Modify: `handoff.py` (`create_ticket`)
- Test: `tests/test_handoff.py`

- [ ] **Step 1: Write the failing test** (append to `tests/test_handoff.py`)

```python
def test_a_taken_ticket_id_moves_on_to_the_next_free_one(tmp_path, monkeypatch):
    (tmp_path / "T-0001.json").write_text("someone else's ticket")
    ids = iter(["T-0001", "T-0002"])            # the first id was grabbed by another session
    monkeypatch.setattr(handoff, "next_ticket_id", lambda folder: next(ids))
    assert handoff.create_ticket(handoff.NOT_IN_DOCS, [], None, tmp_path) == "T-0002"
    assert (tmp_path / "T-0001.json").read_text() == "someone else's ticket"
```

- [ ] **Step 2: Run it to see it fail**

Run: `.venv/bin/pytest tests/test_handoff.py -q`
Expected: FAIL with `FileExistsError`.

- [ ] **Step 3: Implement**: replace `create_ticket` in `handoff.py` with:

```python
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
```

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/pytest tests/test_handoff.py -q`
Expected: all pass, including the existing `test_a_ticket_id_collision_never_overwrites`, which still raises after 5 tries.

- [ ] **Step 5: Commit**

```bash
git add handoff.py tests/test_handoff.py
git commit -m "fix: a ticket id taken by another session moves on to the next free one"
```

---

### Task 4: Reranker cool-down with a visible warning

When the reranker's quota or rate limit is hit, `MIN_SCORE` silently stops applying. Now later reranks are skipped for 10 minutes (no point hammering a used-up quota), and both front ends say so. This changes the spec's "rest of the process" to a 10-minute cool-down, because the per-minute limit clears on its own.

**Files:**
- Modify: `search.py`, `tests/conftest.py`, `app.py` (sidebar), `main.py` (`handle_question`)
- Test: `tests/test_search.py`

**Interfaces:**
- Produces: `search.RERANK_OFF_UNTIL` (float, epoch seconds; 0 = on), `search.COOL_DOWN_SECONDS = 600`, `search.looks_like_quota(error) -> bool`, `search.rerank_warning() -> str | None`

- [ ] **Step 1: Reset the state in tests**: in `tests/conftest.py` add `import search` and, inside `no_real_keys`, add:

```python
    monkeypatch.setattr(search, "RERANK_OFF_UNTIL", 0.0)   # every test starts with the reranker on
```

(This line fails until Step 4 adds the attribute; write the tests first, then implement.)

- [ ] **Step 2: Write the failing tests** (append to `tests/test_search.py`; reuse that file's existing helpers for passages if present, otherwise these are self-contained)

```python
class QuotaError(Exception):
    status = 429


def three_passages():
    return [{"id": f"id{n}", "text": f"t{n}", "source": "s", "section": "", "doc_type": "", "sku": "",
             "score": 0.01} for n in range(3)]


def test_a_quota_error_pauses_the_reranker_and_says_so():
    pc = FakePinecone(error=QuotaError("monthly quota reached"))
    passages, note = search.rerank(pc, "q", three_passages(), 2)
    assert len(passages) == 2 and note.startswith(search.RERANK_SKIPPED)
    assert "reranker paused" in search.rerank_warning()
    search.rerank(pc, "q", three_passages(), 2)
    assert len(pc.calls) == 1                     # the second question did not call the reranker


def test_other_errors_do_not_pause_the_reranker():
    pc = FakePinecone(error=ConnectionError("blip"))
    search.rerank(pc, "q", three_passages(), 2)
    search.rerank(pc, "q", three_passages(), 2)
    assert len(pc.calls) == 2 and search.rerank_warning() is None


def test_the_pause_ends_after_the_cool_down(monkeypatch):
    monkeypatch.setattr(search, "RERANK_OFF_UNTIL", 1.0)   # long in the past
    assert search.rerank_warning() is None


def test_quota_errors_are_recognised():
    assert search.looks_like_quota(QuotaError("x"))
    assert search.looks_like_quota(Exception("Request failed: monthly rerank limit exceeded"))
    assert not search.looks_like_quota(ConnectionError("network down"))
```

Make sure `FakePinecone` is imported in `tests/test_search.py` (`from fakes import ... FakePinecone`).

- [ ] **Step 3: Run them to see them fail**

Run: `.venv/bin/pytest tests/test_search.py -q`
Expected: errors because `search.RERANK_OFF_UNTIL` / `rerank_warning` do not exist.

- [ ] **Step 4: Implement in `search.py`**

Add `import time` at the top. Below `RERANK_SKIPPED`, add:

```python
# When the reranker's monthly quota or per-minute limit is hit, pause it for a while instead of failing
# on every question. While it's paused, MIN_SCORE can't apply, so the front ends show rerank_warning().
COOL_DOWN_SECONDS = 600
RERANK_OFF_UNTIL = 0.0


def looks_like_quota(error):
    status = getattr(error, "status", None) or getattr(error, "status_code", None)
    return status == 429 or any(word in str(error).lower() for word in ("quota", "limit", "too many requests"))


def rerank_warning():
    """A message for the customer-facing screen while the reranker is paused, else None."""
    if time.time() >= RERANK_OFF_UNTIL:
        return None
    return ("Search quality is reduced: the reranker paused after hitting its quota or rate limit, "
            "so the relevance cut-off is off for a few minutes.")
```

Change `rerank` to:

```python
def rerank(pc, query, passages, top_n):
    """Re-order passages with the reranker. Returns (passages, note); the note says if it was skipped."""
    global RERANK_OFF_UNTIL
    if not passages:
        return [], None
    if time.time() < RERANK_OFF_UNTIL:
        return passages[:top_n], f"{RERANK_SKIPPED} (paused after a quota or rate limit)"
    try:
        result = pc.inference.rerank(
            model=config.RERANK_MODEL, query=query,
            documents=[{"id": p["id"], "chunk_text": p["text"]} for p in passages],
            top_n=top_n, rank_fields=["chunk_text"], return_documents=False,
            parameters={"truncate": "END"},
        )
    except Exception as error:   # quota used up, rate limit, network... keep the search order
        if looks_like_quota(error):
            RERANK_OFF_UNTIL = time.time() + COOL_DOWN_SECONDS
        return passages[:top_n], f"{RERANK_SKIPPED} ({type(error).__name__})"
    return [{**passages[item.index], "score": float(item.score)} for item in result.data], None
```

- [ ] **Step 5: Show the warning**

In `app.py` add `import search  # noqa: E402` with the other imports. In `main()`, inside `with st.sidebar:`, right after the AI status success/warning, add:

```python
        if warning := search.rerank_warning():
            st.warning(warning)
```

In `main.py` add `import search` with the other imports. In `handle_question`, right after the loop that prints the `[debug]` notes, add:

```python
    if warning := search.rerank_warning():
        print(f"  Note: {warning}")
```

- [ ] **Step 6: Run the tests**

Run: `.venv/bin/pytest -q`
Expected: all pass.

- [ ] **Step 7: Commit**

```bash
git add search.py tests/conftest.py tests/test_search.py app.py main.py
git commit -m "feat: pause the reranker after a quota or rate limit and warn that the cut-off is off"
```

---

### Task 5: Bracketed phone numbers, and `SentenceStream`

**Files:**
- Modify: `safety.py`
- Test: `tests/test_safety.py`

**Interfaces:**
- Produces: `safety.SentenceStream(show)` with `.feed(piece)`, `.flush()`, `.text`. `show(text_so_far)` receives only redacted text.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_safety.py`)

```python
def test_bracketed_phone_numbers_are_removed():
    for phone in ["(0161) 496 0000", "+44 (0)161 496 0000"]:
        clean, found = safety.redact_pii(f"Call me on {phone} please")
        assert phone not in clean and "PHONE" in found, phone


def test_order_numbers_still_survive_the_phone_pattern():
    clean, _ = safety.redact_pii("Order TN-2024118832 and tn-2024118833, call (0161) 496 0000")
    assert "TN-2024118832" in clean and "tn-2024118833" in clean


def test_sentence_stream_shows_only_whole_sentences():
    shown = []
    stream = safety.SentenceStream(shown.append)
    for piece in ["You can ret", "urn it within 30 days [1]", ". Refunds take 5 ", "days."]:
        stream.feed(piece)
    assert shown == ["You can return it within 30 days [1]."]
    stream.flush()
    assert shown[-1] == stream.text == "You can return it within 30 days [1]. Refunds take 5 days."


def test_sentence_stream_does_not_break_on_prices_or_decimals():
    shown = []
    stream = safety.SentenceStream(shown.append)
    stream.feed("Express costs £7.95 if you order")
    assert shown == []                      # "7.95" is not the end of a sentence


def test_sentence_stream_redacts_before_showing():
    shown = []
    stream = safety.SentenceStream(shown.append)
    stream.feed("Email help@trailnest.example or call (0161) 496 0000. Thanks")
    assert "help@trailnest.example" not in shown[-1] and "(0161) 496 0000" not in shown[-1]
    assert "[EMAIL REMOVED]" in shown[-1]
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/pytest tests/test_safety.py -q`
Expected: the phone tests and the stream tests fail (`AttributeError: ... SentenceStream`).

- [ ] **Step 3: Implement in `safety.py`**

Change the PHONE pattern (keep the list order: CARD, EMAIL, PHONE):

```python
    ("PHONE", re.compile(r"(?:\+|\()?\b\d(?:\)?[\s-]?\(?\d){9,13}\b")),   # 10-14 digits; spaces, dashes, (0161)
```

Add at the end of the file:

```python
# ---------------------------------------------------------------- Streaming

SENTENCE_END = re.compile(r"[.!?](?=\s)|\n")   # "7.95" is not a sentence end: no space after the dot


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
```

Also add `SentenceStream` to the module docstring's list of what the file provides (one line).

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/pytest -q`
Expected: all pass, including the existing card, phone and order-number tests.

- [ ] **Step 5: Commit**

```bash
git add safety.py tests/test_safety.py
git commit -m "feat: SentenceStream releases checked sentences; redact bracketed phone numbers"
```

---

### Task 6: Streaming in the pipeline (`rag.py`) and a streaming fake

**Files:**
- Modify: `rag.py`, `tests/fakes.py`
- Test: `tests/test_rag.py`

**Interfaces:**
- Consumes: `prompts.NOT_IN_DOCS`
- Produces: `rag.answer_question(question, history, clients, doc_type=None, on_text=None)`; `rag.MarkerGuard(on_text)` with `.feed(piece)`, `.finish()`; `rag.ask_llm(..., on_text=None)`; `FakeLLM` replies may be a `list` of pieces (streamed in order; an `Exception` in the list is raised at that point); a `str` reply with `stream=True` is streamed in 4-character pieces.

- [ ] **Step 1: Give `FakeLLM` a streaming mode**: replace `FakeLLM` in `tests/fakes.py` with:

```python
def stream_chunk(text):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


class FakeLLM:
    """llm.chat.completions.create returns the scripted replies in order; an Exception in the list is raised.

    With stream=True, a str reply arrives in 4-character pieces, and a list reply arrives piece by piece
    (an Exception inside that list is raised mid-stream, like a dropped connection).
    """

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

        def create(**kwargs):
            self.calls.append(kwargs)
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            if kwargs.get("stream"):
                pieces = reply if isinstance(reply, list) else [reply[i:i + 4] for i in range(0, len(reply), 4)]
                return self.stream(pieces)
            text = "".join(reply) if isinstance(reply, list) else reply
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

    @staticmethod
    def stream(pieces):
        yield SimpleNamespace(choices=[])          # OpenAI may send a chunk with no choices: must be skipped
        for piece in pieces:
            if isinstance(piece, Exception):
                raise piece
            yield stream_chunk(piece)
```

- [ ] **Step 2: Write the failing tests** (append to `tests/test_rag.py`)

```python
def test_streaming_gives_the_same_result_and_passes_all_the_text_on():
    shown = []
    streamed = rag.answer_question(QUESTION, [], make_clients(FakeLLM(rewrite_reply(QUESTION), "30 days [1].")),
                                   on_text=shown.append)
    plain = rag.answer_question(QUESTION, [], make_clients(FakeLLM(rewrite_reply(QUESTION), "30 days [1].")))
    assert streamed == plain and "".join(shown) == "30 days [1]."
    assert len(shown) > 1                                      # it really arrived in pieces


def test_the_not_in_docs_marker_never_reaches_the_screen():
    for pieces in (["NOT_IN_DOCS"], ["NOT_", "IN_D", "OCS"], ["Hmm, ", "NOT_IN", "_DOCS"]):
        shown = []
        result = rag.answer_question(QUESTION, [], make_clients(FakeLLM(rewrite_reply(QUESTION), pieces)),
                                     on_text=shown.append)
        assert result["handoff"] == handoff.NOT_IN_DOCS, pieces
        assert "NOT_IN_DOCS" not in "".join(shown) and "NOT_" not in "".join(shown), pieces


def test_a_stream_that_breaks_falls_back_to_the_passages():
    shown = []
    pieces = ["30 days ", ConnectionError("dropped")]
    result = rag.answer_question(QUESTION, [], make_clients(FakeLLM(rewrite_reply(QUESTION), pieces)),
                                 on_text=shown.append)
    assert result["answer"].startswith(prompts.AI_FAILED_INTRO)
    assert any("AI error: ConnectionError" in n for n in result["notes"])


def test_hand_offs_stream_nothing():
    shown = []
    clients = make_clients(FakeLLM(rewrite_reply("person please", wants_human=True)))
    rag.answer_question("person please", [], clients, on_text=shown.append)
    assert shown == []


def test_marker_guard_holds_back_only_a_short_tail():
    shown = []
    guard = rag.MarkerGuard(shown.append)
    guard.feed("Returns are free within 30 days.")
    assert "".join(shown) == "Returns are free within 30 days."[:-(len(prompts.NOT_IN_DOCS) - 1)]
    guard.finish()
    assert "".join(shown) == "Returns are free within 30 days."
```

- [ ] **Step 3: Run them to see them fail**

Run: `.venv/bin/pytest tests/test_rag.py -q`
Expected: FAIL with `TypeError: answer_question() got an unexpected keyword argument 'on_text'`.

- [ ] **Step 4: Implement in `rag.py`**

Replace `ask_llm` with:

```python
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
```

Add, after `format_passages`:

```python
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
```

Change `generate` to:

```python
def generate(llm, question, passages, history, on_text=None):
    system_prompt = prompts.ANSWER_SYSTEM.format(context=format_passages(passages))
    return ask_llm(llm, system_prompt, history + [{"role": "user", "text": question}], on_text=on_text)
```

In `answer_question`: change the signature to `def answer_question(question, history, clients, doc_type=None, on_text=None):` and update its docstring to: `"""Answer one question. `history` = recent messages; `clients` = clients.Clients. on_text: optional callback that receives the answer as it streams (never the NOT_IN_DOCS marker)."""`. Replace steps 4 and 5 with:

```python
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
```

- [ ] **Step 5: Run the tests**

Run: `.venv/bin/pytest -q`
Expected: all pass (the existing tests use `str` replies without `stream`, which behave as before).

- [ ] **Step 6: Commit**

```bash
git add rag.py tests/fakes.py tests/test_rag.py
git commit -m "feat: optional streaming in answer_question, with the NOT_IN_DOCS marker held back"
```

---

### Task 7: Stream in the web app, and keep PII notes visible

**Files:**
- Modify: `app.py` (`show_message`, `handle_question`)
- Test: `tests/test_app.py`

- [ ] **Step 1: Write the failing tests** (append to `tests/test_app.py`)

```python
from fakes import FakeDoc, FakeIndex, FakeLLM, FakePinecone, rewrite_reply

QUESTION = "How long do I have to return a tent?"


def fake_clients(*llm_replies):
    doc = FakeDoc("id1", 0.02, chunk_text="Return within 30 days.", source="returns_policy.md",
                  section="Return window", doc_type="policy", sku="")
    return Clients(FakePinecone([(0, 0.9)]), FakeIndex([doc]), FakeLLM(*llm_replies))


def run_question(monkeypatch, tmp_path, question, *llm_replies):
    import streamlit as st
    st.cache_resource.clear()   # app.get_clients() is cached across AppTests: start each test fresh
    monkeypatch.setattr(clients, "connect", lambda: fake_clients(*llm_replies))
    monkeypatch.setattr(config, "FEEDBACK_FILE", tmp_path / "f.jsonl")
    monkeypatch.setattr(config, "TICKETS_DIR", tmp_path / "tickets")
    app = AppTest.from_file(str(config.HERE / "app.py"), default_timeout=30).run()
    app.chat_input[0].set_value(question).run()
    return app


def test_a_streamed_answer_ends_as_one_checked_message_with_sources(monkeypatch, tmp_path):
    app = run_question(monkeypatch, tmp_path, QUESTION,
                       rewrite_reply(QUESTION), "You can return it within 30 days [1]. Thanks for asking.")
    assert not app.exception
    final = app.chat_message[-1]
    assert final.markdown[0].value == "You can return it within 30 days [1]. Thanks for asking."
    assert "▌" not in final.markdown[0].value
    assert any("returns_policy.md" in c.value for c in app.caption)


def test_the_personal_data_note_stays_on_screen(monkeypatch, tmp_path):
    question = "My email is jo@example.com, how long do I have to return a tent?"
    app = run_question(monkeypatch, tmp_path, question, rewrite_reply(QUESTION), "30 days [1].")
    assert any("Removed personal data" in i.value for i in app.info)
    assert all("jo@example.com" not in m.markdown[0].value for m in app.chat_message)
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/pytest tests/test_app.py -q`
Expected: the PII-note test fails (the note is erased by `st.rerun()`). The streaming test may already pass (non-streaming path); it must still pass after the change.

- [ ] **Step 3: Implement in `app.py`**

In `show_message`, right after `st.markdown(message["text"])`, add:

```python
        if message["role"] == "user" and message.get("notes"):
            st.info(" ".join(message["notes"]))        # e.g. "Removed personal data from your question"
```

and change the debug-notes condition to model messages only:

```python
        if show_debug and message["role"] == "model" and message.get("notes"):
            st.caption(" · ".join(message["notes"]))
```

Replace `handle_question` with:

```python
def handle_question(question, clients, doc_type):
    check = safety.check_question(question)
    if not check.allowed:
        for note in check.notes:
            st.warning(note)
        return
    with st.chat_message("user"):
        st.markdown(check.text)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        # Streamed text appears a sentence at a time, each sentence checked first (see safety.SentenceStream).
        stream = safety.SentenceStream(lambda text: placeholder.markdown(text + " ▌"))
        with st.spinner("Searching our help documents..."):
            result = answer_question(check.text, history_for_ai(), clients, doc_type=doc_type,
                                     on_text=stream.feed)
        stream.flush()
    # Save the final, fully checked message; the rerun below replaces the streamed text with it.
    st.session_state.messages += [
        {"role": "user", "text": check.text, "notes": check.notes},
        {"role": "model", "text": safety.check_answer(result["answer"]), "sources": result["sources"],
         "notes": result["notes"], "handoff": result["handoff"], "question": check.text,
         "id": uuid.uuid4().hex},
    ]
    st.session_state.messages = st.session_state.messages[-config.MAX_SAVED_MESSAGES:]
    st.session_state.pending_handoff = result["handoff"]
    st.rerun()
```

Check: `history_for_ai()` and the hand-off ticket's `conversation` copy only `role` and `text`, so the notes never reach OpenAI or tickets. Keep it that way.

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/pytest -q` and `.venv/bin/python -m py_compile app.py`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add app.py tests/test_app.py
git commit -m "feat: stream answers sentence by sentence in the web app; keep personal-data notes visible"
```

---

### Task 8: README diagram and notes, historical headers

**Files:**
- Modify: `README.md`, `docs/superpowers/specs/2026-12-22-shop-support-bot-design.md`, `docs/superpowers/plans/2026-12-22-shop-support-bot.md`

- [ ] **Step 1: Replace the ASCII sketch** (the first fenced block in `README.md`, starting `data/  ─ python ingest.py`) with this section, keeping the intro paragraph above it:

````markdown
## How it works

```mermaid
flowchart TD
    subgraph once["Once: python ingest.py"]
        D["data/ files<br/>md, csv, pdf"] --> C["chunk + metadata"] --> P[("Pinecone index<br/>embeds the text")]
    end
    Q["Customer question"] --> S{"safety check<br/>injection, personal data"}
    S -- blocked --> X["ask to rephrase"]
    S --> R["rewrite follow-ups<br/>spot hand-off cases"]
    R -- "asked for a person,<br/>frustrated, needs an action" --> H
    R --> HS["hybrid search<br/>keyword + meaning, RRF"]
    P -.-> HS
    HS -- "search down" --> H
    HS --> RR["rerank"]
    RR --> G{"good enough?<br/>score ≥ MIN_SCORE"}
    G -- no --> H["🎫 hand off:<br/>ticket for a person"]
    G -- yes --> A["OpenAI answers with citations<br/>streamed a sentence at a time,<br/>each sentence checked"]
    A -- "not in the docs" --> H
    A --> F["👍 / 👎 feedback"]
```

- `ingest.py`: chunks the documents, adds metadata, uploads them. Pinecone embeds the text.
- `safety.py`: blocks prompt injection, removes personal data, checks each streamed sentence.
- `rag.py`: rewrites follow-ups, decides when to hand off, writes the answer with citations.
- `search.py`: keyword and meaning search fused with RRF, then the reranker.
- `handoff.py`: tickets for a person, and the 👍/👎 log. `app.py` and `main.py` are the two front ends.
````

- [ ] **Step 2: Add the Windows line to Quick start**: directly under the code block's first line (`python3.12 -m venv ...`), add a sentence after the block:

```markdown
On Windows, create and activate the environment with `py -3.12 -m venv .venv` and `.venv\Scripts\activate`.
```

- [ ] **Step 3: Add three short sections before `## Results on the sample data`**

```markdown
## Streaming answers

The web app shows the answer while OpenAI is still writing it, one sentence at a time.
Each sentence goes through the same personal-data check as the finished answer before it appears
(`safety.SentenceStream`), and the "not in the docs" signal is held back so it never flashes on screen
(`rag.MarkerGuard`). When the answer is done, it is replaced by the final checked version with its sources.

## Limits to know about

- **Local demo only.** The web app has no login and no rate limit: anyone with the URL could use up your
  OpenAI credit and rerank quota, and `tickets/` and `feedback.jsonl` would collect visitors' emails.
  Add authentication and rate limits before you deploy it.
- **Personal data:** emails, card numbers and phone numbers are removed (order numbers are kept).
  Names, postal addresses and postcodes are not.
- **Prompt injection:** the check catches common phrases, not every rewording. The real protection is that
  the bot can't take actions, treats documents as data, and hands refunds and order changes to a person.
- **Reranker quota:** after a quota or rate-limit error the reranker pauses for 10 minutes and both apps
  say so, because the relevance cut-off can't apply without rerank scores.

## License

MIT: see [LICENSE](LICENSE).
```

- [ ] **Step 4: Historical headers**: in both old docs, insert directly under the `# ...` title line:

```markdown
> **Historical design notes.** Written before the code; the code and README are the source of truth.
```

In the old spec's "Out of scope" section, change `streaming replies` to `streaming replies (added later: see 2026-12-22-streaming-diagram-audit-design.md)`.

- [ ] **Step 5: Check**

Run: `grep -c '```' README.md`
Expected: an even number. Also check that every file the README names exists: `ls LICENSE .streamlit/config.toml safety.py rag.py search.py handoff.py`.

- [ ] **Step 6: Commit**

```bash
git add README.md docs/superpowers/specs/2026-12-22-shop-support-bot-design.md docs/superpowers/plans/2026-12-22-shop-support-bot.md
git commit -m "docs: Mermaid how-it-works diagram, streaming and limits sections, licence, historical headers"
```

---

### Task 9: Live check (manual, needs keys; the controller runs it)

- [ ] **Step 1:** `.venv/bin/pytest -q` with `.env` present and with it moved aside: both pass.
- [ ] **Step 2:** Drive `app.py` with real keys through AppTest. Ask "How long do I have to return something?": the final message shows the 30-day answer with sources, with no `▌` and no `NOT_IN_DOCS`. Ask "What's the weather in Leeds?": a hand-off form appears.
- [ ] **Step 3:** Stream directly through `rag.answer_question(..., on_text=...)` with real keys and print each release: text arrives in more than one piece, and each release ends at a sentence boundary.
- [ ] **Step 4:** Wrong-key check without touching `.env`: run `clients.connect()` with `config.OPENAI_API_KEY` patched to `"sk-wrong"` in a one-off Python snippet. Expected: `SetupError: OpenAI rejected OPENAI_API_KEY ...`.
- [ ] **Step 5:** Push the branch only when the user asks; merge per the user's instruction.
