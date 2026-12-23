"""
Every setting for the project lives in this one file.

Want more passages, no reranking, or keyword-only search? Change a value here.
Secrets (API keys) are NOT written here: they are read from .env (see .env.example).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).parent          # every path is built from this, so any working folder works
load_dotenv(HERE / ".env", override=True)   # the .env file wins over an old exported shell variable

# ---------------------------------------------------------------- Files
DATA_DIR = HERE / "data"                      # the shop's documents
MANIFEST_FILE = HERE / "index_manifest.json"  # which file produced which chunk ids (ingest.py)
HISTORY_FILE = HERE / "chat_history.json"     # terminal chat memory
TICKETS_DIR = HERE / "tickets"                # hand-off tickets
FEEDBACK_FILE = HERE / "feedback.jsonl"       # thumbs up/down log

# ---------------------------------------------------------------- Pinecone
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
INDEX_NAME = os.getenv("PINECONE_INDEX") or "trailnest-support"
NAMESPACE = "__default__"                     # Pinecone's name for the default namespace
EMBED_MODEL = "llama-text-embed-v2"           # Pinecone embeds our text with this (free on Starter)
RERANK_MODEL = "bge-reranker-v2-m3"           # Starter: 500 rerank requests a month
UPSERT_BATCH = 96                             # Pinecone's maximum per upsert for embed indexes

# ---------------------------------------------------------------- Chunking
CHUNK_SIZE = 800       # characters; only sections longer than this are split further
CHUNK_OVERLAP = 100    # characters repeated between the pieces of a split section

# ---------------------------------------------------------------- Retrieval
SEARCH_MODE = "hybrid"   # "hybrid" (keyword + meaning, fused by RRF), "vector" or "keyword"
CANDIDATES = 10          # results fetched from Pinecone and sent to the reranker
TOP_K = 4                # passages the AI finally sees
USE_RERANK = True        # turn off to save the free rerank quota
MIN_SCORE = 0.01         # rerank score (0-1) below which we hand off. Tuned with evals/: off-topic tops out near 0.0001, real questions start near 0.02 (thin margin on that side: re-tune when data changes)
EXCLUDE_ARCHIVED = True  # filter out documents marked status: archived

# ---------------------------------------------------------------- OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL") or "gpt-4.1-mini"

# ---------------------------------------------------------------- Memory
HISTORY_WINDOW = 6         # recent messages sent to the AI (3 questions + 3 answers)
MAX_SAVED_MESSAGES = 50    # older messages are dropped

# ---------------------------------------------------------------- Safety
MIN_QUESTION_WORDS = 2
MAX_QUESTION_CHARS = 1000
MIN_ANSWER_CHARS = 2

# ---------------------------------------------------------------- Web app access (see access.py)
APP_PASSWORD = os.getenv("APP_PASSWORD", "")      # empty = no password, for local use only
ON_RAILWAY = bool(os.getenv("RAILWAY_ENVIRONMENT_NAME") or os.getenv("RAILWAY_PROJECT_ID"))   # set by Railway; the app then insists on a password
SESSION_QUESTION_LIMIT = int(os.getenv("SESSION_QUESTION_LIMIT") or 10)   # per browser session
DAILY_QUESTION_LIMIT = int(os.getenv("DAILY_QUESTION_LIMIT") or 15)       # all visitors together; 15 x 31 days stays under 500 reranks a month

# ---------------------------------------------------------------- Evaluation
EVAL_MODEL = os.getenv("EVAL_MODEL") or OPENAI_MODEL   # the "judge" model
EVAL_EMBEDDING_MODEL = "text-embedding-3-small"        # used by RAGAS answer relevance
