"""
EVALUATION STEP 1: run every eval question through the bot ONCE and save what happened.

    python -m evals.run          (needs both API keys; ~21 rerank requests of your 500/month)

Both scorers (evals/basic.py and evals/ragas_eval.py) then read evals/runs/latest.json, so
they judge exactly the same answers. Keeping "generate" apart from "score" also means you
can re-score without paying for the pipeline again.

For each on-topic question we save the passages found by four modes:
    keyword, vector, hybrid    search only, no rerank
    pipeline                   the real bot with your current config (hybrid + rerank by default)
"""

import json
import sys
from datetime import datetime, timezone

import config
import rag
import search
from clients import SetupError, connect

EVALS_DIR = config.HERE / "evals"
QUESTIONS_FILE = EVALS_DIR / "eval_questions.json"
RUN_FILE = EVALS_DIR / "runs" / "latest.json"
SEARCH_ONLY_MODES = ["keyword", "vector", "hybrid"]
MODES = SEARCH_ONLY_MODES + ["pipeline"]
GROUPS = ["exact_sku", "paraphrase", "rule_plus_exception", "archived_trap", "follow_up",
          "off_topic", "handoff_request"]
SETTINGS = ["SEARCH_MODE", "CANDIDATES", "TOP_K", "USE_RERANK", "MIN_SCORE", "EXCLUDE_ARCHIVED",
            "CHUNK_SIZE", "OPENAI_MODEL"]


def slim(passages):
    return [{"source": p["source"], "text": p["text"], "score": round(p["score"], 4)} for p in passages]


def run_case(case, clients):
    result = rag.answer_question(case["question"], case.get("history", []), clients)
    row = {**case, "query": result["query"], "answer": result["answer"], "handoff": result["handoff"],
           "sources": result["sources"], "notes": result["notes"], "modes": {"pipeline": slim(result["passages"])}}
    if case["reference"] is not None:
        for mode in SEARCH_ONLY_MODES:   # same standalone query, so the comparison is fair
            row["modes"][mode] = slim(search.retrieve(clients, result["query"], mode=mode, use_rerank=False).passages)
    return row


def run_all(cases, clients):
    """Run every case. A case that crashes becomes an error row, so earlier results are never lost."""
    rows = []
    for n, case in enumerate(cases, start=1):
        print(f"\r[run] question {n}/{len(cases)}", end="", flush=True)
        try:
            rows.append(run_case(case, clients))
        except Exception as error:
            rows.append({"question": case["question"], "group": case["group"], "error": type(error).__name__})
    print()
    return rows


def run_warnings(rows):
    """Lines telling the reader the results are not what they look like (empty list = all fine)."""
    lines = []
    good = [row for row in rows if "error" not in row]
    skipped = sum(any(n.startswith(search.RERANK_SKIPPED) for n in row.get("notes", [])) for row in good)
    if skipped:
        lines.append(f"rerank skipped on {skipped}/{len(good)} questions — pipeline results do not reflect rerank")
    if len(good) < len(rows):
        failed = len(rows) - len(good)
        lines.append(f"{failed} {'question' if failed == 1 else 'questions'} failed")
    return lines


def main():
    try:
        clients = connect()
    except SetupError as error:
        sys.exit(str(error))
    if clients.llm is None:
        sys.exit("Evals need OPENAI_API_KEY in .env.")

    cases = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    rows = run_all(cases, clients)

    RUN_FILE.parent.mkdir(parents=True, exist_ok=True)
    RUN_FILE.write_text(json.dumps({
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {name: getattr(config, name) for name in SETTINGS},
        "cases": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")   # ensure_ascii=False keeps "£" readable
    print(f"[run] Saved {len(rows)} results to evals/runs/latest.json. Next: python -m evals.basic")
    for line in run_warnings(rows):
        print(f"[run] WARNING: {line}")


if __name__ == "__main__":
    main()
