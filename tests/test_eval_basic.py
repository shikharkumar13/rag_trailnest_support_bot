import json

from evals import basic
from evals.run import MODES
from fakes import FakeLLM


def passages(*sources):
    return [{"source": s, "text": "t", "score": 0.0} for s in sources]


def on_topic_row(**extra):
    row = {"question": "q", "query": "q", "group": "exact_sku", "reference": "r", "handoff": None,
           "answer": "a [1]", "expected_sources": ["products.csv"],
           "modes": {mode: passages("products.csv, HX-300") for mode in MODES}}
    return {**row, **extra}


def test_source_file_drops_the_page_or_sku():
    assert basic.source_file("hx200_tent_manual.pdf, page 3") == "hx200_tent_manual.pdf"
    assert basic.source_file("faq.md") == "faq.md"


def test_hit_at_k():
    assert basic.hit_at_k(passages("a.md", "b.md"), ["b.md"]) == 1.0
    assert basic.hit_at_k(passages("a.md"), ["b.md"]) == 0.0
    assert basic.hit_at_k(passages("a", "a", "a", "a", "b.md"), ["b.md"]) == 0.0   # 5th place is outside the top 4


def test_reciprocal_rank():
    assert basic.reciprocal_rank(passages("a", "b.md"), ["b.md"]) == 0.5
    assert basic.reciprocal_rank(passages("a"), ["b.md"]) == 0.0


def test_off_topic_case_only_scores_the_hand_off():
    row = {"question": "q", "group": "off_topic", "reference": None, "handoff": "no_relevant_docs", "modes": {}}
    assert basic.score_case(row)["scores"] == {"handoff/ok": 1.0}


def test_on_topic_case_scores_every_mode():
    scores = basic.score_case(on_topic_row())["scores"]
    assert all(scores[f"{m}/hit@4"] == 1.0 and scores[f"{m}/mrr"] == 1.0 for m in MODES)
    assert "answer/faithful" not in scores          # no judge without an LLM


def test_judge_reads_the_supported_flag():
    llm = FakeLLM(json.dumps({"supported": False, "unsupported_claims": ["x"]}))
    assert basic.judge_faithful(llm, on_topic_row()) == 0.0
    assert llm.calls[0]["response_format"] == {"type": "json_object"}


def test_judge_failure_gives_none():
    assert basic.judge_faithful(FakeLLM("not json"), on_topic_row()) is None


def test_judge_returns_none_even_if_the_row_is_broken():
    assert basic.judge_faithful(FakeLLM(), {"query": "q"}) is None   # no "modes" key


def test_hit_label_follows_k():
    assert basic.HIT == f"hit@{basic.K}"


def test_handed_off_answers_are_not_judged():
    scores = basic.score_case(on_topic_row(handoff="not_in_docs"), FakeLLM())["scores"]
    assert "answer/faithful" not in scores


def test_summarise_means_per_group_and_skips_none():
    per_case = [{"group": "a", "scores": {"x": 1.0}}, {"group": "b", "scores": {"x": 0.0, "y": None}}]
    summary = basic.summarise(per_case)
    assert summary["all"] == {"x": 0.5} and summary["a"] == {"x": 1.0} and summary["b"] == {"x": 0.0}


def test_error_rows_are_skipped_when_scoring():
    rows = [on_topic_row(), {"question": "q2", "group": "exact_sku", "error": "IndexError"}]
    assert len(basic.score_all(rows)) == 1


def test_judge_failures_are_counted_and_reported(capsys):
    per_case = [{"group": "g", "scores": {"answer/faithful": 1.0}},
                {"group": "g", "scores": {"answer/faithful": None}}]
    assert basic.judge_counts(per_case) == {"judged": 1, "answers": 2, "failures": 1}
    basic.print_report(basic.summarise(per_case), [{"notes": ["rerank skipped (X)"]}], basic.judge_counts(per_case))
    out = capsys.readouterr().out
    assert "judged 1/2 answers (1 judge failures)" in out
    assert "rerank skipped on 1/1 questions" in out
