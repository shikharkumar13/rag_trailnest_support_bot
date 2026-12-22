"""
EVALUATION STEP 2a: hand-written metrics. Cheap, fast, and the retrieval ones are deterministic.

    python -m evals.basic        (after python -m evals.run)

    hit@4   was a labelled source among the top 4 passages?             (search)
    MRR     1 / rank of the first labelled source (1.0 = ranked first)  (search)
    faithful  one LLM-judge call: is every claim backed by the passages? (answer)
    hand-off  were off-topic questions and requests for a person handed off?

Their weakness: they trust the labels in eval_questions.json. compare.py shows where that misleads.
"""

import json
import sys

import config
import prompts
import rag
from evals.run import MODES, RUN_FILE, run_warnings

BASIC_FILE = RUN_FILE.parent / "basic.json"
K = 4
HIT = f"hit@{K}"      # the label used in scores and reports
GROUP_ORDER = ["all", "exact_sku", "paraphrase", "rule_plus_exception", "archived_trap", "follow_up"]


def source_file(source):
    """'hx200_tent_manual.pdf, page 3' -> 'hx200_tent_manual.pdf' (labels name files)."""
    return source.split(",")[0].strip()


def hit_at_k(passages, expected, k=K):
    return 1.0 if any(source_file(p["source"]) in expected for p in passages[:k]) else 0.0


def reciprocal_rank(passages, expected):
    for rank, p in enumerate(passages, start=1):
        if source_file(p["source"]) in expected:
            return 1 / rank
    return 0.0


def judge_faithful(llm, row):
    """1.0 if the judge says every claim is supported, 0.0 if not, None if the judge failed."""
    try:
        prompt = prompts.JUDGE_PROMPT.format(context=rag.format_passages(row["modes"]["pipeline"]),
                                             question=row["query"], answer=row["answer"])
        verdict = json.loads(rag.ask_llm(llm, prompts.JUDGE_SYSTEM, [{"role": "user", "text": prompt}], want_json=True))
        return 1.0 if verdict["supported"] is True else 0.0
    except Exception:
        return None


def score_case(row, llm=None):
    scores = {}
    if row["reference"] is None:
        scores["handoff/ok"] = 1.0 if row["handoff"] else 0.0
    else:
        for mode in MODES:
            found = row["modes"].get(mode, [])
            scores[f"{mode}/{HIT}"] = hit_at_k(found, row["expected_sources"])
            scores[f"{mode}/mrr"] = reciprocal_rank(found, row["expected_sources"])
        if llm is not None and row["handoff"] is None and row["modes"].get("pipeline"):
            scores["answer/faithful"] = judge_faithful(llm, row)
    return {"question": row["question"], "group": row["group"], "scores": scores}


def score_all(rows, llm=None):
    """Score every row that ran; rows that crashed in evals.run have an "error" and are skipped."""
    return [score_case(row, llm) for row in rows if "error" not in row]


def judge_counts(per_case):
    """How many answers the judge scored, out of how many it was asked about."""
    verdicts = [c["scores"]["answer/faithful"] for c in per_case if "answer/faithful" in c["scores"]]
    judged = sum(v is not None for v in verdicts)
    return {"judged": judged, "answers": len(verdicts), "failures": len(verdicts) - judged}


def summarise(per_case):
    """Mean of every score, overall ("all") and per group. None (judge failed) is skipped."""
    buckets = {}
    for case in per_case:
        for group in ("all", case["group"]):
            for key, value in case["scores"].items():
                if value is not None:
                    buckets.setdefault(group, {}).setdefault(key, []).append(value)
    return {group: {key: sum(v) / len(v) for key, v in keys.items()} for group, keys in buckets.items()}


def print_report(summary, rows=(), judge=None):
    print(f"\n{'group':22}{'mode':10}{HIT:>7}{'MRR':>7}")
    for group in GROUP_ORDER:
        row = summary.get(group, {})
        for mode in MODES:
            if f"{mode}/{HIT}" in row:
                print(f"{group:22}{mode:10}{row[f'{mode}/{HIT}']:>7.2f}{row[f'{mode}/mrr']:>7.2f}")
        print()
    overall = summary.get("all", {})
    if "answer/faithful" in overall:
        print(f"Answers fully supported by their passages (LLM judge): {overall['answer/faithful']:.0%}")
    if judge and judge["answers"]:
        print(f"judged {judge['judged']}/{judge['answers']} answers ({judge['failures']} judge failures)")
    if "handoff/ok" in overall:
        print(f"Off-topic questions and requests for a person handed off: {overall['handoff/ok']:.0%}")
    for line in run_warnings(rows):
        print(f"WARNING: {line}")


def main():
    if not RUN_FILE.exists():
        sys.exit("No run yet. First:  python -m evals.run")
    run = json.loads(RUN_FILE.read_text(encoding="utf-8"))
    llm = None
    if config.OPENAI_API_KEY:
        from openai import OpenAI
        llm = OpenAI(api_key=config.OPENAI_API_KEY, max_retries=2, timeout=20)
    else:
        print("(No OPENAI_API_KEY: skipping the faithfulness judge.)")

    per_case = score_all(run["cases"], llm)
    summary, judge = summarise(per_case), judge_counts(per_case)
    BASIC_FILE.write_text(json.dumps({"settings": run["settings"], "per_case": per_case, "summary": summary, "judge": judge},
                                     indent=2), encoding="utf-8")
    print(f"Settings: {run['settings']}")
    print_report(summary, run["cases"], judge)


if __name__ == "__main__":
    main()
