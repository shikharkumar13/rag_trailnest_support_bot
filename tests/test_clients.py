from types import SimpleNamespace

import httpx
import openai
import pytest

import clients
import config
import ingest
from fakes import FakePinecone


class BrokenPinecone(FakePinecone):
    """A Pinecone whose calls fail, like a revoked key or no internet."""

    def __init__(self):
        super().__init__()

        def boom(name):
            raise ConnectionError("no network")

        self.indexes = type("Indexes", (), {"exists": staticmethod(boom)})()


def use_broken_pinecone(monkeypatch):
    import pinecone
    monkeypatch.setattr(config, "PINECONE_API_KEY", "pc-test")
    monkeypatch.setattr(pinecone, "Pinecone", lambda api_key: BrokenPinecone())


def test_connect_turns_a_pinecone_failure_into_a_friendly_error(monkeypatch):
    use_broken_pinecone(monkeypatch)
    with pytest.raises(clients.SetupError, match=r"Could not reach Pinecone \(ConnectionError\)"):
        clients.connect()


def test_ingest_exits_with_the_friendly_message(monkeypatch):
    use_broken_pinecone(monkeypatch)
    monkeypatch.setattr("sys.argv", ["ingest.py"])
    with pytest.raises(SystemExit) as stop:
        ingest.main()
    assert "Could not reach Pinecone (ConnectionError)" in str(stop.value)


def test_ingest_wraps_the_pinecone_constructor_too(monkeypatch):
    import pinecone
    monkeypatch.setattr(config, "PINECONE_API_KEY", "pc-test")

    def boom(api_key):
        raise ConnectionError("bad key")

    monkeypatch.setattr(pinecone, "Pinecone", boom)
    with pytest.raises(clients.SetupError, match=r"Could not reach Pinecone \(ConnectionError\)"):
        ingest.connect_pinecone()


def openai_error(cls, status):
    request = httpx.Request("GET", "https://api.openai.com/v1/models/x")
    return cls("nope", response=httpx.Response(status, request=request), body=None)


def llm_whose_model_check_raises(error):
    def retrieve(model):
        raise error
    return SimpleNamespace(models=SimpleNamespace(retrieve=retrieve))


def test_a_rejected_openai_key_is_a_setup_error():
    llm = llm_whose_model_check_raises(openai_error(openai.AuthenticationError, 401))
    with pytest.raises(clients.SetupError, match="OpenAI rejected OPENAI_API_KEY"):
        clients.check_openai(llm)


def test_an_unknown_model_is_a_setup_error():
    llm = llm_whose_model_check_raises(openai_error(openai.NotFoundError, 404))
    with pytest.raises(clients.SetupError, match="OPENAI_MODEL"):
        clients.check_openai(llm)


def test_network_trouble_during_the_check_is_ignored():
    clients.check_openai(llm_whose_model_check_raises(ConnectionError("offline")))   # no exception


def test_a_good_key_passes():
    clients.check_openai(SimpleNamespace(models=SimpleNamespace(retrieve=lambda model: {"id": model})))
