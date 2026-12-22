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
from clients import SetupError, pinecone_unreachable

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
    files = (p for p in data_dir.rglob("*") if p.suffix.lower() in SUPPORTED)
    # skip hidden files and folders (like macOS "._faq.md" copies)
    return sorted(p for p in files if not any(part.startswith(".") for part in p.relative_to(data_dir).parts))


# ---------------------------------------------------------------- 4. What changed since last time?

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(path=None):
    """{file: {"sha256": ..., "ids": [...]}} from the last upload, or {} if there is none."""
    try:
        return json.loads((path or config.MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_manifest(manifest, path=None):
    (path or config.MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def plan_sync(current_hashes, manifest):
    """Files that are new or edited, and files that were removed."""
    changed = [k for k, h in current_hashes.items() if manifest.get(k, {}).get("sha256") != h]
    removed = [k for k in manifest if k not in current_hashes]
    return changed, removed


def stale_ids(old_ids, new_ids):
    """Ids the old version of a file had but the new one doesn't (it got shorter)."""
    return sorted(set(old_ids) - set(new_ids))


def current_hashes(data_dir):
    return {p.relative_to(data_dir).as_posix(): file_hash(p) for p in data_files(data_dir)}


def data_changed(data_dir=None, manifest_path=None):
    """True if data/ differs from what was last uploaded (main.py uses this to remind you)."""
    changed, removed = plan_sync(current_hashes(data_dir or config.DATA_DIR), load_manifest(manifest_path))
    return bool(changed or removed)


# ---------------------------------------------------------------- 5. Talk to Pinecone

def upsert_records(index, records):
    for start in range(0, len(records), config.UPSERT_BATCH):   # max 96 per call
        index.documents.upsert(namespace=config.NAMESPACE,
                               documents=records[start:start + config.UPSERT_BATCH])


def delete_ids(index, ids):
    for start in range(0, len(ids), 1000):                      # max 1,000 per call
        index.documents.delete(namespace=config.NAMESPACE, ids=ids[start:start + 1000])


def record_count(index):
    try:
        return int(index.namespaces.describe(name=config.NAMESPACE).record_count)
    except Exception:   # the namespace doesn't exist until the first upsert
        return 0


def wait_for_count(index, expected, timeout=180, poll=5, sleep=time.sleep):
    """Upserts and deletes are applied in the background: wait until the count matches."""
    waited = 0
    while True:
        count = record_count(index)
        if count == expected:
            return True
        if waited >= timeout:
            print(f"[ingest] Still {count}/{expected} records after {timeout}s; Pinecone may need another minute.")
            return False
        print(f"[ingest] Waiting for Pinecone: {count}/{expected} records ready...")
        sleep(poll)
        waited += poll


def sync(index, data_dir=None, manifest_path=None, rebuild=False):
    """Upload new and edited files, delete removed ones. Returns (changed, removed, expected_count)."""
    data_dir = data_dir or config.DATA_DIR
    manifest = {} if rebuild else load_manifest(manifest_path)
    if rebuild:
        try:
            index.documents.delete(namespace=config.NAMESPACE, delete_all=True)
        except Exception:   # nothing to delete yet
            pass
        wait_for_count(index, 0)   # deletes are asynchronous: don't let them race the new upserts

    files = {p.relative_to(data_dir).as_posix(): p for p in data_files(data_dir)}
    hashes = {key: file_hash(path) for key, path in files.items()}
    changed, removed = plan_sync(hashes, manifest)

    for key in removed:
        delete_ids(index, manifest.pop(key)["ids"])
    for key in changed:
        records = load_file(files[key], data_dir)
        new_ids = [r["_id"] for r in records]
        upsert_records(index, records)                     # same ids overwrite the old records
        delete_ids(index, stale_ids(manifest.get(key, {}).get("ids", []), new_ids))
        manifest[key] = {"sha256": hashes[key], "ids": new_ids}
        print(f"[ingest] {key}: {len(records)} chunks uploaded")

    save_manifest(manifest, manifest_path)
    if not changed and not removed:
        print("[ingest] Nothing changed since the last upload.")
    return changed, removed, sum(len(v["ids"]) for v in manifest.values())


def connect_pinecone():
    if not config.PINECONE_API_KEY:
        sys.exit("Put PINECONE_API_KEY in .env first (copy .env.example to .env).")
    from pinecone import Pinecone
    try:
        return Pinecone(api_key=config.PINECONE_API_KEY)
    except Exception as error:
        raise pinecone_unreachable(error) from error


def open_index(pc):
    """Create the index the first time: one text field, searchable by keyword AND by meaning."""
    try:
        index_exists = pc.indexes.exists(config.INDEX_NAME)
    except Exception as error:
        raise pinecone_unreachable(error) from error
    if not index_exists:
        from pinecone import SchemaBuilder
        print(f"[ingest] Creating index '{config.INDEX_NAME}' (takes a minute the first time)...")
        schema = (SchemaBuilder()
                  .add_string_field(name="chunk_text",
                                    # keyword search; stop_words drops filler like "the" and "not"
                                    # (Pinecone requires stemming with it)
                                    full_text_search={"language": "en", "stemming": True, "stop_words": True},
                                    embed={"model": config.EMBED_MODEL})     # meaning search
                  .build())
        pc.indexes.create(name=config.INDEX_NAME, schema=schema)   # waits until the index is ready
    return pc.index(name=config.INDEX_NAME)


# ---------------------------------------------------------------- Command line

def show_search(question):
    """Debug helper: what does each search mode find for one question? (uses 1 rerank request)"""
    import search
    from clients import connect

    try:
        clients = connect()
    except SetupError as error:
        sys.exit(str(error))
    flt = search.build_filter()
    for mode in ("keyword", "vector", "hybrid"):
        print(f"\n== {mode}")
        for p in search.hybrid_search(clients.index, question, mode, flt, config.CANDIDATES):
            print(f"  {p['score']:.4f}  [{p['source']}]  {p['text'][:70]!r}")
    print("\n== hybrid + rerank (these scores are what MIN_SCORE is compared with)")
    candidates = search.hybrid_search(clients.index, question, "hybrid", flt, config.CANDIDATES)
    ranked, note = search.rerank(clients.pc, question, candidates, config.TOP_K)
    for p in ranked:
        print(f"  {p['score']:.4f}  [{p['source']}]  {p['text'][:70]!r}")
    if note:
        print(f"  ({note})")


def main():
    parser = argparse.ArgumentParser(description="Build or update the Pinecone index from data/.")
    parser.add_argument("--rebuild", action="store_true", help="delete everything and upload again")
    parser.add_argument("--search", metavar="QUESTION", help="show what each search mode finds")
    args = parser.parse_args()

    if args.search:
        show_search(args.search)
        return
    try:
        index = open_index(connect_pinecone())
    except SetupError as error:
        sys.exit(str(error))
    changed, removed, expected = sync(index, rebuild=args.rebuild)
    if changed or removed:
        wait_for_count(index, expected)
    print(f"[ingest] Done: {expected} records in '{config.INDEX_NAME}'.")


if __name__ == "__main__":
    main()
