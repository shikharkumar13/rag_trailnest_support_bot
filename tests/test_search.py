import config
import search
from clients import Clients
from fakes import FakeDoc, FakeIndex, FakePinecone


def doc(n, score=0.5):
    return FakeDoc(f"id{n}", score, chunk_text=f"text {n}", source="faq.md", section="s",
                   doc_type="faq", sku="")


def three_passages():
    return search.hybrid_search(FakeIndex([doc(1), doc(2), doc(3)]), "q", "hybrid", None, 10)


def test_filter_excludes_archived_documents_by_default():
    assert search.build_filter() == {"status": {"$eq": "current"}}


def test_filter_adds_the_doc_type():
    assert search.build_filter("product") == {
        "$and": [{"status": {"$eq": "current"}}, {"doc_type": {"$eq": "product"}}]}


def test_archived_filter_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(config, "EXCLUDE_ARCHIVED", False)
    assert search.build_filter() is None
    assert search.build_filter("faq") == {"doc_type": {"$eq": "faq"}}


def test_hybrid_mode_sends_text_and_embed_clauses_fused_by_rrf():
    index = FakeIndex([doc(1)])
    search.hybrid_search(index, "HX-200 weight", "hybrid", None, 10)
    sent = index.searches[0]
    assert [c["type"] for c in sent["score_by"]] == ["text", "embed"]
    assert all(c["fields"] == ["chunk_text"] and c["query"] == "HX-200 weight" for c in sent["score_by"])
    assert sent["fusion"] == {"type": "rrf"} and sent["top_k"] == 10 and "filter" not in sent
    assert sent["namespace"] == config.NAMESPACE and "chunk_text" in sent["include_fields"]


def test_single_modes_send_one_clause_and_no_fusion():
    for mode, kind in (("keyword", "text"), ("vector", "embed")):
        index = FakeIndex()
        search.hybrid_search(index, "q", mode, {"status": {"$eq": "current"}}, 5)
        sent = index.searches[0]
        assert [c["type"] for c in sent["score_by"]] == [kind]
        assert "fusion" not in sent and sent["filter"] == {"status": {"$eq": "current"}}


def test_matches_become_plain_passages():
    [p] = search.hybrid_search(FakeIndex([doc(1, 0.03)]), "q", "hybrid", None, 10)
    assert p == {"id": "id1", "text": "text 1", "source": "faq.md", "section": "s",
                 "doc_type": "faq", "sku": "", "score": 0.03}


def test_rerank_reorders_and_replaces_scores():
    pc = FakePinecone([(2, 0.9), (0, 0.4)])
    ranked, note = search.rerank(pc, "q", three_passages(), top_n=2)
    assert [p["id"] for p in ranked] == ["id3", "id1"] and ranked[0]["score"] == 0.9 and note is None
    sent = pc.calls[0]
    assert sent["model"] == config.RERANK_MODEL and sent["rank_fields"] == ["chunk_text"] and sent["top_n"] == 2
    assert sent["documents"][0] == {"id": "id1", "chunk_text": "text 1"}


def test_rerank_failure_falls_back_to_search_order():
    ranked, note = search.rerank(FakePinecone(error=RuntimeError("quota")), "q", three_passages(), top_n=2)
    assert [p["id"] for p in ranked] == ["id1", "id2"] and "rerank skipped (RuntimeError)" == note


def test_retrieve_without_rerank_keeps_the_top_k(monkeypatch):
    monkeypatch.setattr(config, "TOP_K", 2)
    clients = Clients(FakePinecone(), FakeIndex([doc(1), doc(2), doc(3)]), None)
    found = search.retrieve(clients, "q", use_rerank=False)
    assert [p["id"] for p in found.passages] == ["id1", "id2"] and found.reranked is False


def test_retrieve_with_rerank_marks_the_scores_as_reranked():
    clients = Clients(FakePinecone([(1, 0.8)]), FakeIndex([doc(1), doc(2)]), None)
    found = search.retrieve(clients, "q", use_rerank=True)
    assert found.reranked and [p["id"] for p in found.passages] == ["id2"]


def test_retrieve_with_failed_rerank_is_not_marked_reranked():
    clients = Clients(FakePinecone(error=RuntimeError()), FakeIndex([doc(1)]), None)
    found = search.retrieve(clients, "q", use_rerank=True)
    assert not found.reranked and any("rerank skipped" in n for n in found.notes)


def test_retrieve_with_no_matches_skips_rerank():
    pc = FakePinecone()
    found = search.retrieve(Clients(pc, FakeIndex([]), None), "q", use_rerank=True)
    assert found.passages == [] and pc.calls == []


def test_retrieve_passes_doc_type_and_mode():
    index = FakeIndex([doc(1)])
    search.retrieve(Clients(FakePinecone(), index, None), "q", doc_type="manual", mode="keyword", use_rerank=False)
    sent = index.searches[0]
    assert sent["filter"]["$and"][1] == {"doc_type": {"$eq": "manual"}}
    assert [c["type"] for c in sent["score_by"]] == ["text"]


def test_unknown_mode_gives_a_clear_error():
    import pytest
    with pytest.raises(ValueError, match="Unknown SEARCH_MODE 'fuzzy'"):
        search.score_clauses("q", "fuzzy")


class QuotaError(Exception):
    status = 429


def test_a_quota_error_pauses_the_reranker_and_says_so():
    pc = FakePinecone(error=QuotaError("monthly quota reached"))
    passages, note = search.rerank(pc, "q", three_passages(), 2)
    assert len(passages) == 2 and note.startswith(search.RERANK_SKIPPED)
    assert "reranker paused" in search.rerank_warning()
    search.rerank(pc, "q", three_passages(), 2)
    assert len(pc.calls) == 1                     # the second question did not call the reranker


def test_other_errors_do_not_pause_the_reranker():
    pc = FakePinecone(error=ConnectionError("blip"))
    search.rerank(pc, "q", three_passages(), 2)
    search.rerank(pc, "q", three_passages(), 2)
    assert len(pc.calls) == 2 and search.rerank_warning() is None


def test_the_pause_ends_after_the_cool_down(monkeypatch):
    monkeypatch.setattr(search, "RERANK_OFF_UNTIL", 1.0)   # long in the past
    assert search.rerank_warning() is None


def test_quota_errors_are_recognised():
    assert search.looks_like_quota(QuotaError("x"))
    assert search.looks_like_quota(Exception("Request failed: monthly rerank rate limit exceeded"))
    assert not search.looks_like_quota(ConnectionError("network down"))


def test_a_request_size_limit_error_does_not_pause_the_reranker():
    error = RuntimeError("request size limit exceeded")
    assert not search.looks_like_quota(error)
    pc = FakePinecone(error=error)
    search.rerank(pc, "q", three_passages(), 2)
    assert search.rerank_warning() is None
