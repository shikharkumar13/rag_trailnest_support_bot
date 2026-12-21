import json

import ingest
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


def test_off_topic_case_only_runs_the_pipeline():
    clients = Clients(FakePinecone([(0, 0.01)]), FakeIndex([hx300()]), FakeLLM(rewrite_reply("poem please")))
    case = {"question": "poem please", "group": "off_topic", "expected_sources": [], "reference": None}
    row = run.run_case(case, clients)
    assert set(row["modes"]) == {"pipeline"} and row["handoff"] == "no_relevant_docs"
