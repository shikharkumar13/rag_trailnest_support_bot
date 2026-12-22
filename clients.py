"""
Connect to Pinecone and OpenAI once, and pass the connections around as one bundle.

Pipeline functions take a `Clients` instead of creating their own connections, so tests can
hand them fakes (see tests/fakes.py). This pattern is called dependency injection.
"""

from dataclasses import dataclass

import config


class SetupError(Exception):
    """Something the user must fix (a missing key or index); the message says how."""


def pinecone_unreachable(error):
    """A friendly SetupError for a failed Pinecone call (wrong or revoked key, no internet...)."""
    return SetupError(f"Could not reach Pinecone ({type(error).__name__}). "
                      "Check PINECONE_API_KEY in .env and your internet connection.")


def check_openai(llm):
    """One free call, so a wrong key or model name fails now with a clear message,
    instead of later as quiet "the AI could not be reached" fallbacks."""
    import openai
    try:
        llm.models.retrieve(config.OPENAI_MODEL)
    except openai.AuthenticationError as error:
        raise SetupError("OpenAI rejected OPENAI_API_KEY (wrong, expired or revoked). "
                         "Make a new key at platform.openai.com and put it in .env.") from error
    except openai.NotFoundError as error:
        raise SetupError(f"OpenAI has no model {config.OPENAI_MODEL!r} for this key. "
                         "Check OPENAI_MODEL in config.py.") from error
    except Exception:
        pass   # network trouble and the like: later calls fall back as usual


@dataclass
class Clients:
    pc: object            # Pinecone client: used for reranking
    index: object         # the Pinecone index: used for search
    llm: object | None    # OpenAI client, or None in offline mode


def connect():
    if not config.PINECONE_API_KEY:
        raise SetupError("Put PINECONE_API_KEY in .env first (copy .env.example to .env).")
    from pinecone import Pinecone

    try:
        pc = Pinecone(api_key=config.PINECONE_API_KEY)
        index_exists = pc.indexes.exists(config.INDEX_NAME)
    except Exception as error:
        raise pinecone_unreachable(error) from error
    if not index_exists:
        raise SetupError("No index yet. Build it first with:  python ingest.py")

    llm = None
    if config.OPENAI_API_KEY:
        from openai import OpenAI
        # max_retries: rate limits and busy servers are often gone a moment later.
        # timeout: a stalled call gives up after about a minute in total, then the bot falls back.
        llm = OpenAI(api_key=config.OPENAI_API_KEY, max_retries=2, timeout=20)
        check_openai(llm)
    try:
        index = pc.index(name=config.INDEX_NAME)
    except Exception as error:
        raise pinecone_unreachable(error) from error
    return Clients(pc=pc, index=index, llm=llm)
