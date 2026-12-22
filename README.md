# TrailNest Support Bot: a beginner RAG project

A customer-support chatbot for **TrailNest**, a made-up outdoor-gear shop. It answers questions
from the shop's own documents, cites where each fact came from, and hands the customer to a person
when it can't answer. It's small enough to read in an afternoon, and it covers most of the RAG
techniques used in real products.

```
data/  ─ python ingest.py ─►  chunk + metadata ─►  ONE Pinecone index (Pinecone embeds the text)

Customer question ─► safety ─► rewrite follow-ups ─► hybrid search (keyword + meaning, RRF)
   ─► rerank ─► good enough? ── no ──► hand off: ticket for a person
                    │ yes
                    ▼
   OpenAI answers with [1][2] citations ─► safety ─► 👍/👎 feedback
```

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # paste your PINECONE_API_KEY and OPENAI_API_KEY
python ingest.py                # creates the index and uploads data/ (about a minute)
python main.py                  # chat in the terminal
python -m streamlit run app.py  # or chat in the browser
pytest -q                       # tests: no keys, no network
```

Costs: Pinecone's free Starter plan covers everything. OpenAI usage is a few cents. The one limit to
watch is Starter's **500 rerank requests a month**. With `USE_RERANK = True` each chat question uses 1
(so does `python ingest.py --search`), and one `python -m evals.run` uses about 21 (its 23 questions,
minus the 2 requests for a person that are handed off before any search). Set `USE_RERANK = False`
in `config.py` to save them. After editing `.env`, restart Streamlit: it keeps its connections cached.

## Read the code in this order

| # | File | What you'll learn |
|---|---|---|
| 1 | `config.py` | every setting in one place |
| 2 | `data/` | why each document exists: see the table below |
| 3 | `ingest.py` | chunking (by heading, by row, by page), contextual headers, metadata, stable ids, incremental re-indexing |
| 4 | `search.py` | keyword vs meaning search, RRF fusion, metadata filters, reranking, why the cut-off uses rerank scores |
| 5 | `prompts.py`, `rag.py` | query rewriting, grounded answers with citations, when to hand off |
| 6 | `handoff.py`, `safety.py` | tickets and feedback, prompt-injection and personal-data guardrails |
| 7 | `evals/` | measuring a RAG system two ways and how they differ |
| 8 | `tests/` | testing RAG with fakes instead of real services |

## The sample data teaches on purpose

| File | The trap it sets |
|---|---|
| `returns_policy.md` | the rule (30 days) and its exceptions (used sleeping bags, Final sale) sit in different chunks |
| `returns_policy_2024.md` | **archived** old policy that says 60 days: only the metadata filter keeps it out |
| `products.csv` | `HX-200` vs `HX-300`: meaning search confuses them, keyword search doesn't |
| `warranty.md`, the PDF manual | paraphrases ("my zip is stuck") that keyword search misses |
| `faq.md` | repeats the 30-day rule, so the eval labels miss it (see evals) |

## Five experiments (change one line in `config.py`, then re-run `python -m evals.run`, then `python -m evals.basic`)

`evals.basic` only reads the answers saved by the last `evals.run`, so re-run `evals.run` after every change.

1. `EXCLUDE_ARCHIVED = False`: ask "How long do I have to return something?" and watch "60 days" creep in. The `archived_trap` scores drop.
2. `USE_RERANK = False`: the `pipeline` MRR drops, and off-topic questions are no longer cut off by score; only the AI's `NOT_IN_DOCS` reply catches them.
3. Compare the search modes: `evals.run` always scores `keyword`, `vector` and `hybrid` as search-only rows, whatever `SEARCH_MODE` says, so you can already see keyword win on `exact_sku`, vector win on `paraphrase`, and hybrid do well on both. `SEARCH_MODE` only changes the `pipeline` row: set it to `"keyword"`, then `"vector"`, and watch that row follow.
4. `CHUNK_SIZE = 200` (then `python ingest.py --rebuild`): smaller chunks split rules from their exceptions.
5. `MIN_SCORE = 0.8`: more hand-offs, including questions the bot could have answered. Too low, and it answers off-topic questions.

## Evaluation: hand-written metrics vs RAGAS

```bash
python -m evals.run                 # run the bot once on evals/eval_questions.json, save the results
python -m evals.basic               # hit@4, MRR, a one-call faithfulness judge, hand-off accuracy
pip install -r requirements-eval.txt
python -m evals.ragas_eval          # RAGAS: context precision/recall, faithfulness, answer relevance
python -m evals.ragas_eval --repeat 3   # how much do judge scores wobble between runs?
python -m evals.compare             # side by side, plus where they disagree
```

Both `evals.run` and `evals.basic` print a warning if the reranker was skipped on some questions
(`rerank skipped on N/M questions`: the `pipeline` row then does not reflect rerank), and
`evals.run` says how many questions crashed (they are saved as error rows and skipped when scoring).
`evals.basic` also prints `judged X/Y answers (Z judge failures)` so a flaky judge is visible.

| | Hand-written (`basic.py`) | RAGAS (`ragas_eval.py`) |
|---|---|---|
| Needs | a source label for each question | a reference answer for each question |
| Cost | retrieval metrics free, ~20 judge calls | ~10 LLM calls a question |
| Same result every run? | retrieval: yes | no: use `--repeat` |
| Blind spot | trusts file-level labels | trusts the judge model |

**Rule of thumb:** run the cheap deterministic metrics on every change. Run RAGAS before a release
and to find out *why* something fails. Never trust a single judge run.

## Improving the bot from real feedback

Every 👎 is saved in `feedback.jsonl`. Turn the useful ones into eval cases: copy the `question` into
`evals/eval_questions.json`, write the correct `reference` answer, and list the file that holds it
in `expected_sources`. Fix the documents or settings, and re-run the evals to check the fix held.

## Useful commands

```bash
python ingest.py --search "HX-300 weight"   # what each search mode finds, with scores (1 rerank request)
python ingest.py --rebuild                  # delete everything and upload again
```

Chat commands: `/clear` forgets the conversation, `quit` exits.
