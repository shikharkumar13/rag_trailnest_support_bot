"""
Stand-ins for Pinecone and OpenAI, so tests need no keys and no network.

They copy only the methods our code calls, with the same names and shapes:
    index.documents.upsert / delete / search,  index.namespaces.describe
    pc.inference.rerank
    llm.chat.completions.create
"""

import json
from types import SimpleNamespace


class FakeDoc(dict):
    """Looks like a Pinecone search match: .id, .score, and fields via .get()/[...]."""

    def __init__(self, id, score, **fields):
        super().__init__(fields)
        self.id = id
        self.score = score


class FakeDocuments:
    def __init__(self, index):
        self.index = index

    def upsert(self, namespace, documents):
        assert len(documents) <= 96, "Pinecone caps upserts to embed indexes at 96 documents"
        assert all(d["chunk_text"].strip() for d in documents), "Pinecone rejects empty embed fields"
        for d in documents:
            self.index.records[d["_id"]] = d
        self.index.calls.append(("upsert", len(documents)))

    def delete(self, namespace, ids=None, delete_all=False):
        if delete_all:
            self.index.records.clear()
        for i in ids or []:
            self.index.records.pop(i, None)
        self.index.calls.append(("delete", "all" if delete_all else len(ids)))

    def search(self, **kwargs):
        self.index.searches.append(kwargs)
        if self.index.search_error:
            raise self.index.search_error
        return SimpleNamespace(matches=list(self.index.matches))


class FakeIndex:
    """Stores upserted records in a dict; search returns the `matches` you give it."""

    def __init__(self, matches=(), search_error=None):
        self.records, self.calls, self.searches = {}, [], []
        self.matches, self.search_error = list(matches), search_error
        self.documents = FakeDocuments(self)
        self.namespaces = SimpleNamespace(
            describe=lambda name: SimpleNamespace(record_count=len(self.records)))


class FakePinecone:
    """pc.inference.rerank returns the scripted (position, score) pairs, best first, or raises `error`."""

    def __init__(self, ranking=(), error=None):
        self.calls = []

        def rerank(**kwargs):
            self.calls.append(kwargs)
            if error:
                raise error
            data = [SimpleNamespace(index=i, score=s) for i, s in ranking]
            return SimpleNamespace(data=data[:kwargs["top_n"]])

        self.inference = SimpleNamespace(rerank=rerank)


class FakeLLM:
    """llm.chat.completions.create returns the scripted replies in order; an Exception in the list is raised."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

        def create(**kwargs):
            self.calls.append(kwargs)
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def rewrite_reply(question, **flags):
    """The JSON rag.rewrite() expects from the AI."""
    return json.dumps({"standalone_question": question, "wants_human": False,
                       "frustrated": False, "needs_action": False, **flags})
