"""
EVALUATION STEP 2b: the same answers, scored by RAGAS (an LLM judge library).

    pip install -r requirements-eval.txt      (once)
    python -m evals.ragas_eval                (after python -m evals.run; costs a few cents)
    python -m evals.ragas_eval --repeat 3     (score 3 times: how much do judge scores wobble?)

    context precision   are the passages useful, with the useful ones ranked first?   (search)
    context recall      do the passages contain everything the reference answer says? (search)
    faithfulness        is every claim in the answer backed by the passages?         (answer)
    answer relevance    does the answer address the question?                        (answer)

Unlike hit@4, RAGAS needs no source labels: it reads the passages and compares them with
the reference answer. That costs LLM calls and gives slightly different scores each run.
"""

import argparse
import asyncio
import importlib.util
import json
import math
import os
import sys

import config
from evals.basic import summarise
from evals.run import MODES, RUN_FILE

RAGAS_FILE = RUN_FILE.parent / "ragas.json"


def make_judges():
    """The four RAGAS metrics, each backed by the judge model. ragas is imported here so the
    rest of the project (and its tests) work without it installed."""
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")   # stop ragas sending usage data
    from openai import AsyncOpenAI
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    client = AsyncOpenAI(api_key=config.OPENAI_API_KEY, timeout=60)
    llm = llm_factory(config.EVAL_MODEL, client=client)
    embeddings = embedding_factory("openai", model=config.EVAL_EMBEDDING_MODEL, client=client)
    return {"context_precision": ContextPrecision(llm=llm), "context_recall": ContextRecall(llm=llm),
            "faithfulness": Faithfulness(llm=llm), "answer_relevance": AnswerRelevancy(llm=llm, embeddings=embeddings)}


def value(result):
    """The score as a float. A failed call or a NaN score becomes None, so it can't spoil averages."""
    if isinstance(result, BaseException):   # includes asyncio.CancelledError
        return None
    score = float(result.value)
    return None if math.isnan(score) else score


async def score_case(judges, row):
    scores, jobs, keys = {}, [], []
    for mode in MODES:
        contexts = [p["text"] for p in row["modes"].get(mode, [])]
        if not contexts:   # nothing retrieved: nothing precise, nothing recalled
            scores[f"{mode}/context_precision"] = scores[f"{mode}/context_recall"] = 0.0
            continue
        common = {"user_input": row["query"], "reference": row["reference"], "retrieved_contexts": contexts}
        jobs += [judges["context_precision"].ascore(**common), judges["context_recall"].ascore(**common)]
        keys += [f"{mode}/context_precision", f"{mode}/context_recall"]

    contexts = [p["text"] for p in row["modes"].get("pipeline", [])]
    if row["handoff"] is None and contexts:
        jobs += [judges["faithfulness"].ascore(user_input=row["query"], response=row["answer"], retrieved_contexts=contexts),
                 judges["answer_relevance"].ascore(user_input=row["query"], response=row["answer"])]
        keys += ["answer/faithfulness", "answer/answer_relevance"]

    # The judge calls don't depend on each other, so run them at the same time.
    # return_exceptions=True: one failed call becomes None instead of stopping the run.
    results = await asyncio.gather(*jobs, return_exceptions=True)
    scores.update({key: value(r) for key, r in zip(keys, results)})
    return {"question": row["question"], "group": row["group"], "scores": scores}


async def score_repeats(rows, repeat):
    judges = make_judges()   # one event loop and one client for every call
    repeats = []
    for r in range(repeat):
        cases = []
        for n, row in enumerate(rows, start=1):
            print(f"\r[ragas] run {r + 1}/{repeat}, question {n}/{len(rows)}", end="", flush=True)
            cases.append(await score_case(judges, row))
        repeats.append(cases)
    print()
    return repeats


def combine(repeats):
    """Mean and spread (max - min) of each score across repeated runs."""
    combined = []
    for cases in zip(*repeats):
        values = {key: [c["scores"][key] for c in cases if c["scores"].get(key) is not None]
                  for key in cases[0]["scores"]}
        combined.append({"question": cases[0]["question"], "group": cases[0]["group"],
                         "scores": {k: sum(v) / len(v) if v else None for k, v in values.items()},
                         "spread": {k: max(v) - min(v) if v else None for k, v in values.items()}})
    return combined


def show(v):
    return "  -- " if v is None else f"{v:5.2f}"


def print_report(per_case, repeat):
    overall = summarise(per_case).get("all", {})
    print(f"\n{'mode':10}{'ctx precision':>15}{'ctx recall':>12}")
    for mode in MODES:
        print(f"{mode:10}{show(overall.get(f'{mode}/context_precision')):>15}{show(overall.get(f'{mode}/context_recall')):>12}")
    print(f"\nAnswer faithfulness: {show(overall.get('answer/faithfulness'))}   "
          f"answer relevance: {show(overall.get('answer/answer_relevance'))}")
    if repeat > 1:
        spreads = [(s, key, c["question"]) for c in per_case for key, s in c["spread"].items() if s is not None]
        if spreads:
            worst = max(spreads)
            print(f"\nJudge randomness over {repeat} runs: average spread {sum(s for s, _, _ in spreads) / len(spreads):.2f}, "
                  f"largest {worst[0]:.2f} ({worst[1]} on '{worst[2]}')")


def main():
    parser = argparse.ArgumentParser(description="Score the saved run with RAGAS.")
    parser.add_argument("--repeat", type=int, default=1, help="score N times to see judge randomness")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be 1 or more")
    if importlib.util.find_spec("ragas") is None:
        sys.exit("Needs ragas. Install it once with:  pip install -r requirements-eval.txt")
    if not config.OPENAI_API_KEY:
        sys.exit("Needs OPENAI_API_KEY in .env (RAGAS uses an LLM as the judge).")
    if not RUN_FILE.exists():
        sys.exit("No run yet. First:  python -m evals.run")

    run = json.loads(RUN_FILE.read_text(encoding="utf-8"))
    rows = [row for row in run["cases"] if "error" not in row and row["reference"] is not None]   # off-topic and crashed rows have nothing to judge
    per_case = combine(asyncio.run(score_repeats(rows, args.repeat)))
    RAGAS_FILE.write_text(json.dumps({"settings": run["settings"], "repeat": args.repeat, "per_case": per_case},
                                     indent=2), encoding="utf-8")
    print_report(per_case, args.repeat)


if __name__ == "__main__":
    main()
