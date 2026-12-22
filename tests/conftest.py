"""Shared test setup: every test runs as if there were no .env, so no test can reach a real service."""

import pytest

import config
import search


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    monkeypatch.setattr(config, "PINECONE_API_KEY", "")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    monkeypatch.setattr(search, "RERANK_OFF_UNTIL", 0.0)   # every test starts with the reranker on
