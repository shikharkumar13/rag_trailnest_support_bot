import asyncio
from types import SimpleNamespace

import pytest

from evals import ragas_eval


class FakeMetric:
    def __init__(self, value):
        self.value, self.calls = value, []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.value, Exception):
            raise self.value
        return SimpleNamespace(value=self.value)


def test_module_imports_without_ragas():
    assert callable(ragas_eval.make_judges)   # ragas is only imported inside make_judges()


def test_score_case_scores_each_mode_and_the_answer():
    judges = {"context_precision": FakeMetric(0.5), "context_recall": FakeMetric(1.0),
              "faithfulness": FakeMetric(RuntimeError("judge broke")), "answer_relevance": FakeMetric(0.9)}
    row = {"question": "q", "query": "standalone q", "group": "g", "reference": "r", "handoff": None, "answer": "a",
           "modes": {"keyword": [], "vector": [{"text": "t"}], "hybrid": [{"text": "t"}], "pipeline": [{"text": "t"}]}}
    scores = asyncio.run(ragas_eval.score_case(judges, row))["scores"]
    assert scores["keyword/context_recall"] == 0.0            # nothing retrieved = nothing recalled
    assert scores["vector/context_recall"] == 1.0 and scores["pipeline/context_precision"] == 0.5
    assert scores["answer/faithfulness"] is None              # a failed judge call is None, not a crash
    assert scores["answer/answer_relevance"] == 0.9
    assert judges["context_recall"].calls[0]["user_input"] == "standalone q"


def test_handed_off_answers_get_no_answer_scores():
    judges = {name: FakeMetric(1.0) for name in ("context_precision", "context_recall", "faithfulness", "answer_relevance")}
    row = {"question": "q", "query": "q", "group": "g", "reference": "r", "handoff": "not_in_docs", "answer": "x",
           "modes": {m: [{"text": "t"}] for m in ("keyword", "vector", "hybrid", "pipeline")}}
    scores = asyncio.run(ragas_eval.score_case(judges, row))["scores"]
    assert "answer/faithfulness" not in scores and judges["faithfulness"].calls == []


def test_combine_gives_mean_and_spread():
    first = [{"question": "q", "group": "g", "scores": {"x": 0.2, "y": None}}]
    second = [{"question": "q", "group": "g", "scores": {"x": 0.6, "y": None}}]
    [case] = ragas_eval.combine([first, second])
    assert case["scores"]["x"] == pytest.approx(0.4) and case["spread"]["x"] == pytest.approx(0.4)
    assert case["scores"]["y"] is None and case["spread"]["y"] is None


def test_nan_becomes_none():
    assert ragas_eval.value(SimpleNamespace(value=float("nan"))) is None
    assert ragas_eval.value(SimpleNamespace(value=0.5)) == 0.5


def test_cancelled_calls_count_as_failures():
    assert ragas_eval.value(asyncio.CancelledError()) is None


def test_repeat_must_be_at_least_one(monkeypatch):
    monkeypatch.setattr("sys.argv", ["ragas_eval", "--repeat", "0"])
    with pytest.raises(SystemExit):
        ragas_eval.main()
