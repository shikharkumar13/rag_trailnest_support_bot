"""
STEP 2 OF RAG: find the passages that answer a question.

    hybrid search (keyword + meaning, fused by Pinecone)  ->  rerank  ->  top passages

Why both kinds of search?
    keyword ("text")  finds exact words, like the product code "HX-300". Other shared words count
                      too, so it can still rank the wrong passage first (see Results in README.md)
    meaning ("embed") finds paraphrases: "my zip is stuck" matches "Zip keeps sticking"
Pinecone runs both and merges them with Reciprocal Rank Fusion (RRF): a passage ranked
high in either list ends up high in the merged list.

Why rerank? Search compares the question with each passage separately and quickly. A
reranker reads the question and each passage TOGETHER, which is slower but more accurate,
so we use it only on the top 10. Its scores (0-1) also tell us when nothing relevant was
found; RRF scores can't, because they only reflect positions in the two lists.
"""

import time
from dataclasses import dataclass, field

import config

FIELDS = ["chunk_text", "source", "section", "doc_type", "sku"]   # what Pinecone returns per match


def build_filter(doc_type=None):
    """Metadata filter: skip archived documents, and optionally search only one kind of document."""
    parts = []
    if config.EXCLUDE_ARCHIVED:
        parts.append({"status": {"$eq": "current"}})
    if doc_type:
        parts.append({"doc_type": {"$eq": doc_type}})
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else {"$and": parts}


def score_clauses(query, mode):
    text = {"type": "text", "fields": ["chunk_text"], "query": query}     # keyword (full-text) search
    embed = {"type": "embed", "fields": ["chunk_text"], "query": query}   # meaning (vector) search
    clauses = {"hybrid": [text, embed], "keyword": [text], "vector": [embed]}
    if mode not in clauses:
        raise ValueError(f"Unknown SEARCH_MODE {mode!r}; use one of {', '.join(clauses)}")
    return clauses[mode]


def to_passage(match):
    """Pinecone's match -> a plain dict, so no other file needs to know Pinecone's types."""
    return {"id": match.id, "text": match.get("chunk_text", ""), "source": match.get("source", ""),
            "section": match.get("section", ""), "doc_type": match.get("doc_type", ""),
            "sku": match.get("sku", ""), "score": float(match.score)}


def hybrid_search(index, query, mode, flt, k):
    request = {"namespace": config.NAMESPACE, "top_k": k,
               "score_by": score_clauses(query, mode), "include_fields": FIELDS}
    if mode == "hybrid":
        request["fusion"] = {"type": "rrf"}   # two clauses need a fusion rule
    if flt:
        request["filter"] = flt
    return [to_passage(m) for m in index.documents.search(**request).matches]


RERANK_SKIPPED = "rerank skipped"   # start of the note added when the reranker fails (evals look for it)

# When the reranker's monthly quota or per-minute limit is hit, pause it for a while instead of failing
# on every question. While it's paused, MIN_SCORE can't apply, so the front ends show rerank_warning().
COOL_DOWN_SECONDS = 600
RERANK_OFF_UNTIL = 0.0


def looks_like_quota(error):
    status = getattr(error, "status", None) or getattr(error, "status_code", None)
    return status == 429 or any(word in str(error).lower() for word in ("rate limit", "quota", "too many requests"))


def rerank_warning():
    """A message for the customer-facing screen while the reranker is paused, else None."""
    if time.time() >= RERANK_OFF_UNTIL:
        return None
    return ("Search quality is reduced: the reranker paused after hitting its quota or rate limit, "
            "so the relevance cut-off is off for a few minutes.")


def rerank(pc, query, passages, top_n):
    """Re-order passages with the reranker. Returns (passages, note); the note says if it was skipped."""
    global RERANK_OFF_UNTIL
    if not passages:
        return [], None
    if time.time() < RERANK_OFF_UNTIL:
        return passages[:top_n], f"{RERANK_SKIPPED} (paused after a quota or rate limit)"
    try:
        result = pc.inference.rerank(
            model=config.RERANK_MODEL, query=query,
            documents=[{"id": p["id"], "chunk_text": p["text"]} for p in passages],
            top_n=top_n, rank_fields=["chunk_text"], return_documents=False,
            parameters={"truncate": "END"},
        )
    except Exception as error:   # quota used up, rate limit, network... keep the search order
        if looks_like_quota(error):
            RERANK_OFF_UNTIL = time.time() + COOL_DOWN_SECONDS
        return passages[:top_n], f"{RERANK_SKIPPED} ({type(error).__name__})"
    return [{**passages[item.index], "score": float(item.score)} for item in result.data], None


@dataclass
class Retrieval:
    passages: list
    reranked: bool                          # True = scores are rerank scores (0-1), usable for MIN_SCORE
    notes: list = field(default_factory=list)


def retrieve(clients, query, doc_type=None, mode=None, use_rerank=None):
    mode = mode or config.SEARCH_MODE
    use_rerank = config.USE_RERANK if use_rerank is None else use_rerank

    candidates = hybrid_search(clients.index, query, mode, build_filter(doc_type), config.CANDIDATES)
    notes = [f"search ({mode}): {len(candidates)} candidates"]
    if not candidates:
        return Retrieval([], False, notes)
    if not use_rerank:
        return Retrieval(candidates[:config.TOP_K], False, notes)

    passages, note = rerank(clients.pc, query, candidates, config.TOP_K)
    if note:
        return Retrieval(passages, False, notes + [note])
    notes.append("reranked: " + ", ".join(f"{p['score']:.2f}" for p in passages))
    return Retrieval(passages, True, notes)
