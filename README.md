# TrailNest Support Bot: a beginner RAG project

A customer-support chatbot for **TrailNest**, a made-up outdoor-gear shop. It answers questions
from the shop's own documents, cites where each fact came from, and hands the customer to a person
when it can't answer. It's small enough to read in an afternoon, and it covers most of the RAG
techniques used in real products.

**New to RAG?** Download the project and open [`comprehensive_explain.html`](comprehensive_explain.html) in your
browser. It explains the architecture first, then every function one by one.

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
    G -- yes --> A["OpenAI answers with citations<br/>then a last safety check"]
    A -- "not in the docs" --> H
    A --> F["👍 / 👎 feedback"]
```

- `ingest.py`: chunks the documents, adds metadata, uploads them. Pinecone embeds the text.
- `safety.py`: blocks prompt injection, removes personal data, checks the answer.
- `rag.py`: rewrites follow-ups, decides when to hand off, writes the answer with citations.
- `search.py`: keyword and meaning search fused with RRF, then the reranker.
- `handoff.py`: tickets for a person, and the 👍/👎 log. `access.py`: password and question limits for the web app. `app.py` and `main.py` are the two front ends.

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

On Windows, create and activate the environment with `py -3.12 -m venv .venv` and `.venv\Scripts\activate`.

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
| 4 | `search.py` | keyword vs meaning search, RRF fusion, reranking, why the cut-off uses rerank scores |
| 5 | `prompts.py`, `rag.py` | query rewriting, grounded answers with citations, when to hand off |
| 6 | `handoff.py`, `safety.py` | tickets and feedback, prompt-injection and personal-data guardrails |
| 7 | `evals/` | measuring a RAG system two ways and how they differ |
| 8 | `tests/` | testing RAG with fakes instead of real services |

## The sample data teaches on purpose

Keep only current documents in `data/`: the bot treats everything there as true.

| File | The trap it sets |
|---|---|
| `returns_policy.md` | the rule (30 days) and its exceptions (used sleeping bags, Final sale) sit in different chunks |
| `products.csv` | `HX-200` vs `HX-300`: near-identical rows. Textbook says meaning search mixes them up and keyword search doesn't. Test it yourself (see Results) |
| `warranty.md`, the PDF manual | paraphrases ("my zip is stuck") that keyword search misses |
| `manuals/sb10_care_guide.md` | its washing section is longer than `CHUNK_SIZE`, so it is split into pieces that each keep the heading |
| `faq.md` | repeats the 30-day rule, so the eval labels miss it (see evals) |

## Four experiments (change one line in `config.py`, then re-run `python -m evals.run`, then `python -m evals.basic`)

`evals.basic` only reads the answers saved by the last `evals.run`, so re-run `evals.run` after every change.

1. `USE_RERANK = False`: the `pipeline` MRR drops, and off-topic questions are no longer cut off by score; only the AI's `NOT_IN_DOCS` reply catches them.
2. Compare the search modes: `evals.run` always scores `keyword`, `vector` and `hybrid` as search-only rows, whatever `SEARCH_MODE` says, so you can already compare them on `exact_sku` (the textbook winner is keyword; see Results for what actually happened), `paraphrase` (vector wins) and both together (hybrid). `SEARCH_MODE` only changes the `pipeline` row: set it to `"keyword"`, then `"vector"`, and watch that row follow.
3. `CHUNK_SIZE = 200` (then `python ingest.py --rebuild`): smaller chunks split rules from their exceptions.
4. `MIN_SCORE = 0.8` (the tuned value is 0.01): more hand-offs, including questions the bot could have answered. Too low, and it answers off-topic questions.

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

`--rebuild` deletes records, not the index, so it keeps the index's schema. To pick up a schema change in `ingest.py`, delete the index in the Pinecone console first, then run `python ingest.py`.

Chat commands: `/clear` forgets the conversation, `quit` exits.

## Deploy to Railway

This puts the web app (`app.py`) online behind a password. Railway's button names can change; these were
checked against its docs in December 2026.

### Before you start

You need:

- a [Railway](https://railway.com) account with your GitHub account linked. Check the [current plans](https://docs.railway.com/pricing/plans) for costs
- this project in a GitHub repository that you own (fork it, or push your copy)
- your Pinecone and OpenAI API keys
- a monthly budget set in your OpenAI account, because visitors' questions spend your credit

### Step 1: build the Pinecone index from your computer

The web app only reads the index. It never creates it. In the project folder, with your `.env` filled in:

```bash
python ingest.py
```

Wait for `[ingest] Done: 45 records in 'trailnest-support'.` (your number changes if you edit `data/`).

### Step 2: choose a password

Make a long random one, and save it in your password manager:

```bash
python -c "import secrets; print(secrets.token_urlsafe(24))"
```

### Step 3: push your code to GitHub

```bash
git status                  # .env must NOT be in the list
git push origin main
```

`.env` is in `.gitignore`, so your keys stay on your computer. You give them to Railway in step 5.

### Step 4: create the Railway project

1. Open the [Railway dashboard](https://railway.com/dashboard) and click **New Project**.
2. Choose **GitHub repo**. If your repository isn't listed, give the Railway GitHub app access to it.
3. Click your repository, then choose **Add variables** (not **Deploy Now**, because the app isn't set up yet).

### Step 5: add the variables

In the service's **Variables** tab, click **New Variable** for each one, or paste them all into the **RAW Editor**:

```
PINECONE_API_KEY=your-pinecone-key
OPENAI_API_KEY=your-openai-key
APP_PASSWORD=the-password-from-step-2
RAILPACK_PYTHON_VERSION=3.12
```

| Variable | Needed? | What it does |
|---|---|---|
| `PINECONE_API_KEY` | yes | must belong to the same Pinecone project you used in step 1 |
| `OPENAI_API_KEY` | yes | without it, the app only shows the matching passages |
| `APP_PASSWORD` | yes | without it, the app stays locked on Railway |
| `RAILPACK_PYTHON_VERSION` | recommended | the Python version this project is tested on |
| `PINECONE_INDEX` | only if you changed it | the index name, `trailnest-support` by default |
| `OPENAI_MODEL` | optional | `gpt-4.1-mini` by default |
| `SESSION_QUESTION_LIMIT` | optional | questions per browser session, 10 by default |
| `DAILY_QUESTION_LIMIT` | optional | questions a day for all visitors together, 15 by default |

Don't add `PORT`: Railway sets it.

### Step 6: set the start command

In the service's **Settings**, find the **Start Command** setting and enter:

```
python -m streamlit run app.py --server.address 0.0.0.0 --server.port $PORT
```

**Don't skip this.** Without it, Railway finds `main.py` and starts the terminal chat, not the web app.

While you are in **Settings**:

- Keep **one replica**: each replica counts the daily questions separately.
- Optional: add an HTTP **healthcheck** with the path `/_stcore/health`. Railway then switches to a new version only once it responds.

### Step 7: deploy

Click **Deploy** to apply your changes. Open the **Deployments** tab and follow the logs. The app has started when
you see `You can now view your Streamlit app in your browser`. Ignore the addresses printed below it.

### Step 8: get a public address

In **Settings → Networking → Public Networking**, click **Generate Domain**. If it asks for a port, use the one the app
is listening on, shown in the deploy logs. You get an address ending in `.up.railway.app`.

### Step 9: check that it works

1. Open the address. You should see a password box. Log in.
2. The sidebar should say `AI: OpenAI (gpt-4.1-mini)`.
3. Ask "How long do I have to return something?". It should say 30 days, with a source.
4. Ask "What is the capital of Australia?". It should offer to pass you to a person.

### Updating it later

| You changed | What to do |
|---|---|
| a file in `data/` | run `python ingest.py` on your computer. No deploy is needed, but push the file too, so GitHub matches |
| code or `config.py` | push to `main`. Railway deploys it by itself if autodeploy is on |
| `CHUNK_SIZE` or `CHUNK_OVERLAP` | run `python ingest.py --rebuild`, then push |
| a key, the password or a limit | edit it in **Variables**, then deploy the change |

If an update breaks the app, open **Deployments**, click the three dots on the last good one and choose **Rollback**.

### If something goes wrong

Some messages mention `.env`. On Railway, that means the **Variables** tab.

| What you see | How to fix it |
|---|---|
| "This app is locked: set the APP_PASSWORD variable" | add `APP_PASSWORD` in **Variables** and deploy |
| "Put PINECONE_API_KEY in .env first" | add `PINECONE_API_KEY` in **Variables** and deploy |
| "No index yet" | run step 1. If you did, check that `PINECONE_INDEX` and the Pinecone key match your `.env` |
| "Could not reach Pinecone" | the key is probably wrong or was revoked: paste it again, with no spaces |
| "OpenAI rejected OPENAI_API_KEY" | make a new key and replace the old one |
| "Offline mode" in the sidebar | `OPENAI_API_KEY` is missing |
| the logs show the terminal chat, then `Bye!`, and the app stops | the start command is missing: see step 6 |
| the build fails while installing packages | check that `RAILPACK_PYTHON_VERSION` is `3.12` |
| "Application failed to respond", or a 502 error | check the start command has `0.0.0.0` and `$PORT`, and that the domain's port matches the logs |
| a push doesn't start a deployment | check the connected branch is `main` and autodeploy is on, in **Settings** |

### Good to know

- **Tickets and feedback don't last.** They are files inside the container, so each new deployment deletes them.
- **The daily limit restarts at 0 whenever the app restarts.** That includes waking up if you turn on Railway's **Serverless** setting.
- See [Limits to know about](#limits-to-know-about) before you share the address.

## Limits to know about

- **Access is basic:** one shared password, 10 questions per browser session and 15 a day in total.
  Logging in again starts a new session; the daily limit still applies, but it resets when the app restarts.
  Set a monthly budget in OpenAI too. The terminal chat and the evals are not limited.
- **Tickets and feedback are local files:** `tickets/` holds visitors' emails and `feedback.jsonl` their questions.
  Railway deletes both on every redeploy.
- **Personal data:** emails, card numbers and phone numbers are removed (order numbers are kept).
  Names, postal addresses and postcodes are not.
- **Prompt injection:** the check catches common phrases, not every rewording. The real protection is that
  the bot can't take actions, treats documents as data, and hands refunds and order changes to a person.
- **Reranker quota:** when the reranker fails (for example, the monthly quota is used up), the bot keeps the search
  order and the relevance cut-off can't apply. The debug notes say "rerank skipped".

## License

MIT: see [LICENSE](LICENSE).

## Results on the sample data

The hand-written scores are from 2026-12-26, on the current documents (45 chunks, 23 questions), with `SEARCH_MODE="hybrid"`, `CANDIDATES=10`, `TOP_K=4`, `USE_RERANK=True`, `MIN_SCORE=0.01`, `CHUNK_SIZE=800`, `gpt-4.1-mini`, `llama-text-embed-v2` and `bge-reranker-v2-m3`.

The RAGAS scores and the list of disagreements are from 2026-12-22 (RAGAS run twice, same settings) and have not been re-run. Since then `manuals/sb10_care_guide.md` was added, and an archived 2024 returns policy and the filter that hid it were removed.

```
mode         hit@4     MRR   |  ctx precision  ctx recall
       (hand-written, 12-26) |     (RAGAS: LLM judge, 12-22)
keyword       0.94    0.81   |           0.69        0.83
vector        0.94    0.94   |           0.98        1.00
hybrid        0.94    0.89   |           0.89        1.00
pipeline      1.00    1.00   |           0.99        1.00

Answers (12-26): basic judge says supported  1.00   hand-offs correct  1.00
Answers (12-22): RAGAS faithfulness  0.97   RAGAS answer relevance  0.83

Where they disagree (4, from 12-22):
  [keyword ] right file, wrong chunk         hit@4=1 but context recall=0.00        Can I pay with PayPal?
  [keyword ] right file, wrong chunk         hit@4=1 but context recall=0.00        How long is its warranty?
  [vector  ] answer in an unlabelled place   hit@4=0 but context recall=1.00        How long is its warranty?
  [hybrid  ] answer in an unlabelled place   hit@4=0 but context recall=1.00        How long is its warranty?
```

What we learned:

- **The full pipeline (hybrid + rerank) is the only mode that gets every question right.** Each single search mode misses at least one.
- **Keyword search only just ties with vector search on exact product codes** (`exact_sku` MRR: both 1.00). The textbook says keyword search should win here, but a modern embedding model tells `HX-200` from `HX-300` on this small catalogue. Keyword search nearly slipped: "What does the HX-300 weigh?" shares the words *what* and *does* with the warranty heading "What is not covered… does not cover", so the right row scored 6.15 and the warranty passage 6.13. In the 12-22 run, on slightly different documents, the warranty passage came first (keyword MRR 0.88). Stop-word removal doesn't catch those words. Keyword search still matters for codes when the catalogue is big or the codes are unusual, so measure on your own data.
- **Vector search won on paraphrases**, as expected (`paraphrase` MRR: vector 1.00, keyword 0.70).
- **The cut-off had to be tuned.** At the starting value of 0.3, three real questions (next-day delivery, a sale jacket, import duties) were handed to a person: the right passage was found, but its rerank score was only 0.02–0.04. Off-topic questions top out at about 0.0001, so `MIN_SCORE` went down to 0.01, roughly halfway. After that every real question was answered, and every off-topic question and request for a person was still handed off. The margin is thin on the real-question side (the weakest real question scored 0.02, only 2× the cut-off), so re-tune when you add documents or questions. A wrong hand-off fails safe: it creates a ticket, not a wrong answer.
- **The two eval methods disagree in ways you can learn from.** Hand-written hit@4 counts the right *file*; RAGAS checks whether the *chunk* holds the answer. The RAGAS judge barely varied between runs (largest spread 0.08).

