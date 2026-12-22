import json

import config
import ingest
import search
from clients import Clients
from evals import run
from fakes import FakeDoc, FakeIndex, FakeLLM, FakePinecone, rewrite_reply


def test_eval_questions_are_well_formed():
    cases = json.loads(run.QUESTIONS_FILE.read_text(encoding="utf-8"))
    files = {p.name for p in ingest.data_files()}
    assert len(cases) >= 20
    for case in cases:
        assert case["group"] in run.GROUPS
        assert (case["reference"] is None) == (case["expected_sources"] == [])
        assert set(case["expected_sources"]) <= files, case["question"]
        if case["group"] == "follow_up":
            assert case["history"]


def hx300():
    return FakeDoc("id1", 0.02, chunk_text="HX-300 ... 2.9 kg", source="products.csv, HX-300",
                   section="s", doc_type="product", sku="HX-300")


def test_run_case_reuses_the_pipeline_passages_and_searches_other_modes_without_rerank():
    pc = FakePinecone([(0, 0.9)])
    clients = Clients(pc, FakeIndex([hx300()]), FakeLLM(rewrite_reply("What does the HX-300 weigh?"), "2.9 kg [1]."))
    case = {"question": "What does the HX-300 weigh?", "group": "exact_sku",
            "expected_sources": ["products.csv"], "reference": "2.9 kg"}
    row = run.run_case(case, clients)
    assert set(row["modes"]) == set(run.MODES) and row["answer"] == "2.9 kg [1]."
    assert row["modes"]["pipeline"][0] == {"source": "products.csv, HX-300", "text": "HX-300 ... 2.9 kg", "score": 0.9}
    assert len(pc.calls) == 1          # only the pipeline used the (rate-limited) reranker


def test_search_only_modes_search_the_rewritten_query():
    index = FakeIndex([hx300()])
    clients = Clients(FakePinecone([(0, 0.9)]), index,
                      FakeLLM(rewrite_reply("What does the HX-300 weigh?"), "2.9 kg [1]."))
    case = {"question": "and its weight?", "group": "follow_up", "expected_sources": ["products.csv"],
            "reference": "2.9 kg", "history": []}
    run.run_case(case, clients)
    queries = {clause["query"] for request in index.searches for clause in request["score_by"]}
    assert queries == {"What does the HX-300 weigh?"}   # 1 pipeline search + 3 search-only modes, all rewritten
    assert len(index.searches) == 4


def test_latest_json_keeps_non_ascii_readable(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "RUN_FILE", tmp_path / "latest.json")
    monkeypatch.setattr(run, "QUESTIONS_FILE", tmp_path / "q.json")
    run.QUESTIONS_FILE.write_text(json.dumps([{"question": "poem please", "group": "off_topic",
                                               "expected_sources": [], "reference": None}]))
    clients = Clients(FakePinecone([(0, 0.01)]), FakeIndex([hx300()]), FakeLLM(rewrite_reply("cost £5")))
    monkeypatch.setattr(run, "connect", lambda: clients)
    run.main()
    assert "£5" in run.RUN_FILE.read_text(encoding="utf-8")


def test_off_topic_case_only_runs_the_pipeline(monkeypatch):
    monkeypatch.setattr(config, "MIN_SCORE", 0.5)   # pinned, so tuning config.py can't break this test
    clients = Clients(FakePinecone([(0, 0.01)]), FakeIndex([hx300()]), FakeLLM(rewrite_reply("poem please")))
    case = {"question": "poem please", "group": "off_topic", "expected_sources": [], "reference": None}
    row = run.run_case(case, clients)
    assert set(row["modes"]) == {"pipeline"} and row["handoff"] == "no_relevant_docs"


def test_row_keeps_the_pipeline_notes():
    clients = Clients(FakePinecone([(0, 0.9)]), FakeIndex([hx300()]), FakeLLM(rewrite_reply("poem please")))
    case = {"question": "poem please", "group": "off_topic", "expected_sources": [], "reference": None}
    assert any(n.startswith("search") for n in run.run_case(case, clients)["notes"])


def test_a_failing_case_becomes_an_error_row_and_the_others_survive():
    good = {"question": "poem please", "group": "off_topic", "expected_sources": [], "reference": None}
    bad = {"question": "boom", "group": "exact_sku", "expected_sources": []}   # no "reference" key: run_case raises
    clients = Clients(FakePinecone([(0, 0.01)]), FakeIndex([hx300()]), FakeLLM(rewrite_reply("poem please")))
    rows = run.run_all([good, bad], clients)
    assert rows[0]["question"] == "poem please" and "error" not in rows[0]
    assert rows[1] == {"question": "boom", "group": "exact_sku", "error": "KeyError"}


def test_run_warnings_count_rerank_fallbacks_and_failures():
    rows = [{"notes": ["search (hybrid): 3 candidates", search.RERANK_SKIPPED + " (RateLimitError)"]},
            {"notes": ["reranked: 0.90"]},
            {"question": "q", "group": "g", "error": "IndexError"}]
    lines = run.run_warnings(rows)
    assert "rerank skipped on 1/2 questions — pipeline results do not reflect rerank" in lines
    assert "1 question failed" in lines
    assert "2 questions failed" in run.run_warnings([{"error": "A"}, {"error": "B"}])
    assert run.run_warnings([{"notes": ["reranked: 0.90"]}]) == []
