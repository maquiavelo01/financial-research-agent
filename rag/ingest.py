"""
Document ingestion pipeline.

Loads all PDF files from the ``data/`` directory, splits them into chunks,
generates Gemini embeddings, and stores them in a persistent ChromaDB
collection.

Run standalone:
    python -m rag.ingest
"""

from __future__ import annotations

import glob
import os
import sys
import time

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR
from rag.vector_store import get_vector_store


def load_pdfs(data_dir: str = DATA_DIR):
    """Load every PDF found in *data_dir* and return a flat list of pages."""
    pdf_paths = glob.glob(os.path.join(data_dir, "*.pdf"))
    if not pdf_paths:
        print(f"[ingest] No PDF files found in {data_dir}")
        return []

    all_pages = []
    for path in pdf_paths:
        print(f"[ingest] Loading {os.path.basename(path)} ...")
        loader = PyPDFLoader(path)
        pages = loader.load()
        all_pages.extend(pages)
        print(f"         -> {len(pages)} pages loaded")

    print(f"[ingest] Total pages loaded: {len(all_pages)}")
    return all_pages


def chunk_documents(pages, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    """Split pages into smaller overlapping chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    print(f"[ingest] Created {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})")
    return chunks


def ingest(data_dir: str = DATA_DIR) -> int:
    """
    Full ingestion pipeline: load PDFs -> chunk -> embed -> store.

    The pipeline is **resumable**: it checks how many chunks are already
    stored in ChromaDB and skips those batches so you can re-run after
    hitting a daily rate limit without re-embedding everything.

    Returns the total number of chunks in the store after ingestion.
    """
    pages = load_pdfs(data_dir)
    if not pages:
        return 0

    chunks = chunk_documents(pages)
    if not chunks:
        return 0

    store = get_vector_store()

    # Check how many chunks are already stored (for resume support).
    existing = store._collection.count()
    if existing >= len(chunks):
        print(f"[ingest] ChromaDB already contains {existing} chunks — nothing to do.")
        return existing

    if existing > 0:
        print(f"[ingest] Resuming — {existing} chunks already in ChromaDB, "
              f"{len(chunks) - existing} remaining.")

    # Skip chunks that were already embedded in a previous run.
    remaining_chunks = chunks[existing:]

    print("[ingest] Embedding and storing chunks in ChromaDB ...")

    # Add in batches with rate-limit handling.
    # Free-tier Gemini limits: 100 requests/min, 1000 requests/day.
    batch_size = 50
    total_batches = (len(remaining_chunks) + batch_size - 1) // batch_size
    stored = 0
    for i in range(0, len(remaining_chunks), batch_size):
        batch = remaining_chunks[i : i + batch_size]
        batch_num = i // batch_size + 1

        # Retry with back-off on rate-limit errors.
        for attempt in range(3):
            try:
                store.add_documents(batch)
                break
            except Exception as exc:
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    if "PerDay" in str(exc) or "per_day" in str(exc):
                        print(f"\n[ingest] Daily quota exhausted after storing "
                              f"{existing + stored} chunks total.")
                        print("[ingest] Re-run this command tomorrow to continue.")
                        return existing + stored
                    wait = 60 * (attempt + 1)
                    print(f"         -> rate limited, retrying in {wait}s ...")
                    time.sleep(wait)
                else:
                    raise
        else:
            print(f"\n[ingest] Failed batch {batch_num} after 3 retries. "
                  f"Stored {existing + stored} chunks so far.")
            print("[ingest] Re-run this command to continue.")
            return existing + stored

        stored += len(batch)
        print(f"         -> stored batch {batch_num}/{total_batches} "
              f"({len(batch)} chunks, {existing + stored} total)")
        if batch_num < total_batches:
            time.sleep(60)

    total = existing + stored
    print(f"[ingest] Done — {total} chunks stored in ChromaDB.")
    return total


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Allow running as `python -m rag.ingest` from the project root.
    # Ensure the project root is on sys.path so `config` can be imported.
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    count = ingest()
    if count == 0:
        print("\nNo documents were ingested. Add PDF files to the data/ folder and try again.")
