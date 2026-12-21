"""
STEP 1 OF RAG: turn the shop's documents into searchable records in Pinecone.

    load  ->  chunk (one strategy per file type)  ->  add metadata  ->  upsert text to Pinecone

Pinecone embeds the text itself (integrated embedding) and also indexes it for keyword
(full-text) search, so we only ever send plain text.

    python ingest.py                      upload new and changed files, delete removed ones
    python ingest.py --rebuild            delete everything and upload again
    python ingest.py --search "question"  show what each search mode finds
"""

import argparse
import csv
import hashlib
import json
import re
import sys
import time

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config

SUPPORTED = (".md", ".csv", ".pdf")


# ---------------------------------------------------------------- 1. Read

def read_front_matter(text):
    """Split a '---' metadata block off the top of a Markdown file. Returns (metadata, body).

        ---
        doc_type: policy
        status: archived
        ---
    """
    if not text.startswith("---\n"):
        return {}, text
    header, _, body = text[4:].partition("\n---\n")
    meta = {}
    for line in header.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip()
    return meta, body


# ---------------------------------------------------------------- 2. Chunk

def split_long(text, size, overlap):
    """Cut text longer than `size` at natural break points: paragraphs, lines, sentences, words."""
    if len(text) <= size:
        return [text]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""], keep_separator="end",
    )
    return splitter.split_text(text)


def chunk_markdown(body, size=None, overlap=None):
    """One chunk per '## ' section, each starting with '<title> › <heading>' (a contextual header).

    The header matters: a chunk that just says "Sale items are final." means little on its
    own; "Returns Policy › Exceptions" tells both the search and the AI what it is about.
    """
    size, overlap = size or config.CHUNK_SIZE, overlap or config.CHUNK_OVERLAP
    title, heading, lines, sections = "Untitled", "Overview", [], []
    for line in body.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line[3:].strip(), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines).strip()))

    chunks = []
    for heading, text in sections:
        if text:
            for piece in split_long(text, size, overlap):
                chunks.append((heading, f"{title} › {heading}\n{piece.strip()}"))
    return chunks


def product_text(row):
    """Structured data needs no chunking: one CSV row becomes one sentence."""
    return (f"{row['sku']} {row['name']} ({row['category']}): £{row['price']}, "
            f"{row['colour']}, {row['weight_kg']} kg. {row['description']}")


def manual_sku(filename):
    """'hx200_tent_manual.pdf' -> 'HX-200', so manual chunks carry their product's SKU."""
    match = re.match(r"([a-z]+)(\d+)_", filename)
    return f"{match[1].upper()}-{match[2]}" if match else ""


# ---------------------------------------------------------------- 3. Records

def load_file(path, data_dir=None):
    """Read one file and return its Pinecone records, with ids '<file>#<n>'.

    The ids are stable: the same file gives the same ids, so re-uploading overwrites
    records instead of duplicating them.
    """
    data_dir = data_dir or config.DATA_DIR
    key = path.relative_to(data_dir).as_posix()
    suffix = path.suffix.lower()
    pieces = []

    if suffix == ".md":
        meta, body = read_front_matter(path.read_text(encoding="utf-8"))
        for section, text in chunk_markdown(body):
            pieces.append({"chunk_text": text, "source": path.name, "section": section,
                           "doc_type": meta.get("doc_type", "policy"), "sku": meta.get("sku", ""),
                           "status": meta.get("status", "current")})
    elif suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pieces.append({"chunk_text": product_text(row), "source": f"{path.name}, {row['sku']}",
                               "section": row["name"], "doc_type": "product", "sku": row["sku"],
                               "status": "current"})
    elif suffix == ".pdf":
        sku = manual_sku(path.name)
        for page_number, page in enumerate(PdfReader(path).pages, start=1):
            text = (page.extract_text() or "").strip()   # a scanned (image-only) page gives ""
            if not text:
                continue
            for piece in split_long(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                pieces.append({"chunk_text": f"{path.name} › page {page_number}\n{piece.strip()}",
                               "source": f"{path.name}, page {page_number}",
                               "section": f"page {page_number}", "doc_type": "manual", "sku": sku,
                               "status": "current"})

    pieces = [p for p in pieces if p["chunk_text"].strip()]   # Pinecone rejects empty embed fields
    return [{"_id": f"{key}#{n}", **piece} for n, piece in enumerate(pieces)]


def data_files(data_dir=None):
    data_dir = data_dir or config.DATA_DIR
    return sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in SUPPORTED)
