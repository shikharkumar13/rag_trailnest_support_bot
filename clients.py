"""
Connect to Pinecone and OpenAI once, and pass the connections around as one bundle.

Pipeline functions take a `Clients` instead of creating their own connections, so tests can
hand them fakes (see tests/fakes.py). This pattern is called dependency injection.
"""

from dataclasses import dataclass

import config


class SetupError(Exception):
    """Something the user must fix (a missing key or index); the message says how."""


@dataclass
class Clients:
    pc: object            # Pinecone client: used for reranking
    index: object         # the Pinecone index: used for search
    llm: object | None    # OpenAI client, or None in offline mode


def connect():
    if not config.PINECONE_API_KEY:
        raise SetupError("Put PINECONE_API_KEY in .env first (copy .env.example to .env).")
    from pinecone import Pinecone

    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    if not pc.indexes.exists(config.INDEX_NAME):
        raise SetupError("No index yet. Build it first with:  python ingest.py")

    llm = None
    if config.OPENAI_API_KEY:
        from openai import OpenAI
        # max_retries: rate limits and busy servers are often gone a moment later.
        llm = OpenAI(api_key=config.OPENAI_API_KEY, max_retries=3)
    return Clients(pc=pc, index=pc.index(name=config.INDEX_NAME), llm=llm)
