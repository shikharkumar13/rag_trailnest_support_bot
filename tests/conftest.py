"""Shared test setup: every test runs as if there were no .env, so no test can reach a real service."""

import pytest

import access
import config
import search


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    monkeypatch.setattr(config, "PINECONE_API_KEY", "")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    monkeypatch.setattr(config, "APP_PASSWORD", "")
    monkeypatch.setattr(config, "ON_RAILWAY", False)
    monkeypatch.setattr(config, "SESSION_QUESTION_LIMIT", 10)
    monkeypatch.setattr(config, "DAILY_QUESTION_LIMIT", 15)
    monkeypatch.setattr(access, "DAILY", access.DailyCounter())   # every test starts a new day
    monkeypatch.setattr(search, "RERANK_OFF_UNTIL", 0.0)   # every test starts with the reranker on
