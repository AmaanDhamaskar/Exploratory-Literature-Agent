#!/usr/bin/env python3
"""
PDF Ingestor — builds the ChromaDB vector database from the local PDF corpus.

Usage:
    python src/pdf_ingestor.py [--papers-dir PAPERS_DIR] [--db-dir DB_DIR]

Defaults:
    --papers-dir  ./papers
    --db-dir      ./chroma_db

The script is idempotent: chunks already present (by ID) are skipped.
Re-run after adding new PDFs to update the index.

Chunking strategy:
    Text is extracted page-by-page via pypdf, then split at paragraph
    boundaries (double newlines). Short paragraphs are merged into the current
    chunk until it exceeds CHUNK_TARGET characters. The last two sentences of
    each chunk are prepended to the next chunk as a context overlap.
"""

import argparse
import pathlib
import re
import sys

import chromadb
import pypdf
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# ── Configuration ─────────────────────────────────────────────────────────────
DEFAULT_PAPERS_DIR = pathlib.Path("papers")
DEFAULT_DB_DIR = pathlib.Path("chroma_db")
COLLECTION_NAME = "lit_review_papers"
MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_TARGET = 800      # target characters per chunk
CHUNK_OVERLAP = 2       # number of trailing sentences to carry into next chunk
MIN_CHUNK_LEN = 80      # discard chunks shorter than this (headers, page numbers)


# ── PDF text extraction ────────────────────────────────────────────────────────
def extract_pages(pdf_path: pathlib.Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for every page."""
    try:
        reader = pypdf.PdfReader(str(pdf_path))
    except Exception as exc:
        print(f"    [warn] could not open {pdf_path.name}: {exc}")
        return []

    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        # collapse excessive whitespace while keeping paragraph breaks
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        pages.append((i + 1, text.strip()))
    return pages


# ── Text chunking ──────────────────────────────────────────────────────────────
def _trailing_sentences(text: str, n: int) -> str:
    """Return the last n sentences of text for overlap."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(sentences[-n:]) if sentences else ""


def chunk_page(text: str, target: int = CHUNK_TARGET) -> list[str]:
    """
    Split a page's text into chunks of roughly `target` characters.
    Splits at paragraph boundaries; merges short paragraphs.
    Carries a sentence-level overlap into each new chunk.
    """
    paragraphs = re.split(r"\n{2,}", text)
    chunks: list[str] = []
    current = ""
    overlap = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        candidate = (overlap + " " + para).strip() if (current == "" and overlap) else \
                    (current + " " + para).strip()

        if len(candidate) > target and current:
            chunks.append(current.strip())
            overlap = _trailing_sentences(current, CHUNK_OVERLAP)
            current = (overlap + " " + para).strip()
        else:
            current = candidate

    if current.strip():
        chunks.append(current.strip())

    return chunks


# ── arXiv ID extraction ────────────────────────────────────────────────────────
def arxiv_id_from_filename(name: str) -> str:
    """Extract '2005.11401' from '2005.11401_RAG_Lewis2020.pdf'."""
    m = re.match(r"(\d{4}\.\d{4,5})", name)
    return m.group(1) if m else name.replace(".pdf", "")


# ── Ingest one PDF ─────────────────────────────────────────────────────────────
def ingest_pdf(
    pdf_path: pathlib.Path,
    collection: chromadb.Collection,
) -> tuple[int, int]:
    """
    Add chunks from pdf_path to collection.
    Returns (chunks_added, chunks_skipped).
    """
    paper_id = arxiv_id_from_filename(pdf_path.name)
    pages = extract_pages(pdf_path)
    if not pages:
        return 0, 0

    added = skipped = 0
    global_chunk_idx = 0

    for page_num, page_text in pages:
        if not page_text:
            continue
        for chunk in chunk_page(page_text):
            if len(chunk) < MIN_CHUNK_LEN:
                continue

            chunk_id = f"{paper_id}_p{page_num:04d}_c{global_chunk_idx:04d}"
            global_chunk_idx += 1

            # idempotency: skip if already indexed
            existing = collection.get(ids=[chunk_id])
            if existing["ids"]:
                skipped += 1
                continue

            collection.add(
                ids=[chunk_id],
                documents=[chunk],
                metadatas=[{
                    "source": pdf_path.name,
                    "paper_id": paper_id,
                    "page": page_num,
                    "chunk_index": global_chunk_idx - 1,
                }],
            )
            added += 1

    return added, skipped


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs into ChromaDB")
    parser.add_argument("--papers-dir", type=pathlib.Path, default=DEFAULT_PAPERS_DIR)
    parser.add_argument("--db-dir", type=pathlib.Path, default=DEFAULT_DB_DIR)
    args = parser.parse_args()

    papers_dir: pathlib.Path = args.papers_dir
    db_dir: pathlib.Path = args.db_dir

    pdf_paths = sorted(papers_dir.glob("*.pdf"))
    if not pdf_paths:
        print(f"No PDFs found in {papers_dir}/")
        print("Run:  python download_papers.py")
        sys.exit(1)

    print(f"Found {len(pdf_paths)} PDFs in {papers_dir}/")
    print(f"Building ChromaDB at {db_dir}/  (model: {MODEL_NAME})\n")

    # Set up ChromaDB with sentence-transformers embeddings
    ef = SentenceTransformerEmbeddingFunction(
        model_name=MODEL_NAME,
        device="cpu",
        normalize_embeddings=True,
    )
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    total_added = total_skipped = 0
    for i, pdf_path in enumerate(pdf_paths, 1):
        print(f"[{i:2d}/{len(pdf_paths)}] {pdf_path.name}", end=" ... ", flush=True)
        added, skipped = ingest_pdf(pdf_path, collection)
        total_added += added
        total_skipped += skipped
        status = f"{added} added"
        if skipped:
            status += f", {skipped} skipped (already indexed)"
        print(status)

    print(f"\n{'='*60}")
    print(f"Total chunks added:   {total_added}")
    print(f"Total chunks skipped: {total_skipped}")
    print(f"Total chunks in DB:   {collection.count()}")
    print(f"\nNext step: register the MCP server")
    print(f"  claude mcp add literature-review -- python src/mcp_server.py")


if __name__ == "__main__":
    main()
