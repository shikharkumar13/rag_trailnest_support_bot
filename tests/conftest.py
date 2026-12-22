"""Shared test setup: every test runs as if there were no .env, so no test can reach a real service."""

import pytest

import config


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    monkeypatch.setattr(config, "PINECONE_API_KEY", "")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
