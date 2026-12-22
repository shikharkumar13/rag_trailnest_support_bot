"""
EVALUATION STEP 3: hand-written metrics and RAGAS, side by side, and where they disagree.

    python -m evals.compare      (after evals.basic and evals.ragas_eval)

Disagreements are the interesting part. Each one teaches what a metric can't see:
    right file, wrong chunk        hit@4 says yes, but RAGAS recall says the passages lack the answer:
                                   file-level labels can't tell sections apart.
    answer in an unlabelled place  hit@4 says no, but RAGAS recall says the answer is there:
                                   the labels missed a file (e.g. the FAQ repeats the 30-day rule).
    faithfulness judges disagree   two LLM judges read the same answer differently: never trust one run.
"""

import json
import sys

from evals.basic import BASIC_FILE, HIT, summarise
from evals.ragas_eval import RAGAS_FILE
from evals.run import MODES

AGREE_AT = 0.5   # context recall at or above this counts as "the passages contain the answer"


def find_disagreements(basic_cases, ragas_cases):
    ragas_by_question = {c["question"]: c for c in ragas_cases}
    found = []
    for b in basic_cases:
        r = ragas_by_question.get(b["question"])
        if r is None:
            continue
        for mode in MODES:
            hit, recall = b["scores"].get(f"{mode}/{HIT}"), r["scores"].get(f"{mode}/context_recall")
            if hit is None or recall is None:
                continue
            if hit == 1.0 and recall < AGREE_AT:
                found.append({"question": b["question"], "mode": mode, "kind": "right file, wrong chunk",
                              "detail": f"{HIT}=1 but context recall={recall:.2f}"})
            elif hit == 0.0 and recall >= AGREE_AT:
                found.append({"question": b["question"], "mode": mode, "kind": "answer in an unlabelled place",
                              "detail": f"{HIT}=0 but context recall={recall:.2f}"})
        mine, theirs = b["scores"].get("answer/faithful"), r["scores"].get("answer/faithfulness")
        if mine is not None and theirs is not None and (mine == 1.0) != (theirs >= AGREE_AT):
            found.append({"question": b["question"], "mode": "answer", "kind": "faithfulness judges disagree",
                          "detail": f"basic judge={'supported' if mine == 1.0 else 'unsupported'}, "
                                    f"RAGAS faithfulness={theirs:.2f}"})
    return found


def show(v):
    return "  -- " if v is None else f"{v:5.2f}"


def main():
    if not BASIC_FILE.exists() or not RAGAS_FILE.exists():
        sys.exit("Run both scorers first:  python -m evals.basic  and  python -m evals.ragas_eval")
    basic = json.loads(BASIC_FILE.read_text(encoding="utf-8"))
    ragas = json.loads(RAGAS_FILE.read_text(encoding="utf-8"))
    b, r = summarise(basic["per_case"])["all"], summarise(ragas["per_case"])["all"]

    print(f"\nSettings: {basic['settings']}\n")
    print(f"{'mode':10}{HIT:>8}{'MRR':>8}   |{'ctx precision':>15}{'ctx recall':>12}")
    print(f"{'':10}{'(hand-written)':<16}   |{'(RAGAS: LLM judge)':>27}")
    for mode in MODES:
        print(f"{mode:10}{show(b.get(f'{mode}/{HIT}')):>8}{show(b.get(f'{mode}/mrr')):>8}   |"
              f"{show(r.get(f'{mode}/context_precision')):>15}{show(r.get(f'{mode}/context_recall')):>12}")
    print(f"\nAnswers: basic judge says supported {show(b.get('answer/faithful'))}   "
          f"RAGAS faithfulness {show(r.get('answer/faithfulness'))}   "
          f"RAGAS answer relevance {show(r.get('answer/answer_relevance'))}")

    disagreements = find_disagreements(basic["per_case"], ragas["per_case"])
    print(f"\nWhere they disagree ({len(disagreements)}):")
    for d in disagreements:
        print(f"  [{d['mode']:8}] {d['kind']:31} {d['detail']:38} {d['question']}")
    if not disagreements:
        print("  none this run")


if __name__ == "__main__":
    main()
