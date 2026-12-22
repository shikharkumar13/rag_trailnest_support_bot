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
