#!/usr/bin/env python3
"""
Literature Review MCP Server

Exposes four tools and two prompt templates to Claude Code:

Tools:
  search_papers        — full-text search against Semantic Scholar
  get_paper_details    — retrieve abstract, references, TL;DR for a single paper
  get_citations        — list papers that cite a given paper
  query_local_library  — semantic search over the local PDF corpus (RAG)

Prompts:
  conservative_review  — rigorous, local-library-first, cautious claims
  exploratory_gaps     — forward-looking, external-search-first, gap taxonomy

Environment variables:
  SEMANTIC_SCHOLAR_API_KEY  — optional; raises rate limit from ~10 req/min to 100/min
  PAPERS_DIR                — path to PDF directory (default: ./papers)
  DB_DIR                    — path to ChromaDB directory (default: ./chroma_db)

Usage:
  python src/mcp_server.py

Registration with Claude Code:
  claude mcp add literature-review -- python src/mcp_server.py
"""

import os
import pathlib
import sys

import chromadb
import httpx
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from mcp.server.fastmcp import FastMCP

# Allow running from repo root or from src/
_repo_root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root))

from src.prompts import CONSERVATIVE_REVIEW, EXPLORATORY_GAPS  # noqa: E402

# ── Configuration ─────────────────────────────────────────────────────────────
SS_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")
DB_DIR = pathlib.Path(os.environ.get("DB_DIR", _repo_root / "chroma_db"))
PAPERS_DIR = pathlib.Path(os.environ.get("PAPERS_DIR", _repo_root / "papers"))
COLLECTION_NAME = "lit_review_papers"
MODEL_NAME = "all-MiniLM-L6-v2"
SS_BASE = "https://api.semanticscholar.org/graph/v1"

# ── FastMCP server ─────────────────────────────────────────────────────────────
mcp = FastMCP(
    "literature-review",
    instructions=(
        "You are a research assistant specializing in identifying emerging research "
        "directions based on current literature.\n\n"
        "Available tools:\n"
        "  search_papers        — search Semantic Scholar by keyword\n"
        "  get_paper_details    — get abstract, references, TL;DR for a paper ID\n"
        "  get_citations        — find papers that cite a given paper\n"
        "  query_local_library  — semantic search over ~20 local PDFs (RAG)\n\n"
        "Use the MCP prompts to adopt a structured research methodology:\n"
        "  conservative_review  — rigorous, citation-heavy, notes limitations\n"
        "  exploratory_gaps     — forward-looking, identifies open problems\n\n"
        "Always attribute claims to specific papers. Never fabricate citations."
    ),
)


# ── ChromaDB (loaded once at startup) ─────────────────────────────────────────
def _load_collection() -> chromadb.Collection | None:
    if not DB_DIR.exists():
        return None
    try:
        _ef = SentenceTransformerEmbeddingFunction(
            model_name=MODEL_NAME,
            device="cpu",
            normalize_embeddings=True,
        )
        client = chromadb.PersistentClient(path=str(DB_DIR))
        return client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=_ef,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception as exc:
        print(f"[warn] Could not load ChromaDB collection: {exc}", file=sys.stderr)
        return None


_collection = _load_collection()


# ── Semantic Scholar helpers ───────────────────────────────────────────────────
def _ss_headers() -> dict[str, str]:
    h: dict[str, str] = {"Accept": "application/json"}
    if SS_API_KEY:
        h["x-api-key"] = SS_API_KEY
    return h


def _fmt_authors(authors: list[dict], max_n: int = 4) -> str:
    names = [a.get("name", "") for a in authors[:max_n]]
    suffix = " et al." if len(authors) > max_n else ""
    return ", ".join(names) + suffix


# ══════════════════════════════════════════════════════════════════════════════
# Tool 1 — search_papers
# ══════════════════════════════════════════════════════════════════════════════
@mcp.tool()
def search_papers(query: str, limit: int = 10) -> str:
    """
    Search Semantic Scholar for papers matching a natural-language query.

    Returns title, year, authors, citation count, and a truncated abstract for
    each result. Paper IDs returned here can be passed to get_paper_details or
    get_citations for deeper investigation.

    Args:
        query: Search query (keywords, title fragment, research question, etc.)
        limit: Maximum number of results to return (1–100, default 10)
    """
    limit = max(1, min(int(limit), 100))
    fields = (
        "paperId,title,year,authors,abstract,"
        "citationCount,openAccessPdf,fieldsOfStudy"
    )
    try:
        r = httpx.get(
            f"{SS_BASE}/paper/search",
            params={"query": query, "limit": limit, "fields": fields},
            headers=_ss_headers(),
            timeout=25,
        )
    except httpx.TimeoutException:
        return "Error: Semantic Scholar request timed out. Try again."

    if r.status_code == 429:
        return (
            "Rate limited by Semantic Scholar (HTTP 429). "
            "Wait ~15 seconds and retry. "
            "Set SEMANTIC_SCHOLAR_API_KEY to raise the limit."
        )
    if not r.is_success:
        return f"Semantic Scholar error {r.status_code}: {r.text[:400]}"

    data = r.json()
    papers = data.get("data", [])
    if not papers:
        return f"No results found for query: '{query}'"

    total = data.get("total", len(papers))
    lines = [f"Found {total:,} total results; showing {len(papers)}:\n"]

    for p in papers:
        authors = _fmt_authors(p.get("authors", []))
        abstract = (p.get("abstract") or "No abstract available.")[:250]
        fields_of_study = ", ".join(p.get("fieldsOfStudy") or []) or "N/A"
        oa = p.get("openAccessPdf")
        oa_str = f"\n  Open Access: {oa['url']}" if oa else ""

        lines.append(
            f"ID: {p.get('paperId', 'N/A')}\n"
            f"Title: {p.get('title', 'N/A')}\n"
            f"Year: {p.get('year', 'N/A')}  |  "
            f"Citations: {p.get('citationCount', 'N/A')}  |  "
            f"Fields: {fields_of_study}\n"
            f"Authors: {authors}{oa_str}\n"
            f"Abstract: {abstract}..."
        )

    return "\n\n---\n\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Tool 2 — get_paper_details
# ══════════════════════════════════════════════════════════════════════════════
@mcp.tool()
def get_paper_details(paper_id: str) -> str:
    """
    Retrieve full details for a single paper from Semantic Scholar.

    The paper_id can be:
      - A Semantic Scholar paper ID (hex string from search_papers results)
      - 'arXiv:2005.11401'  (arXiv ID with prefix)
      - A DOI: '10.18653/v1/2021.acl-long.561'

    Returns: title, authors, year, venue, citation count, TL;DR, full abstract,
    and the top 15 references.

    Args:
        paper_id: Identifier for the paper (see formats above)
    """
    fields = (
        "paperId,title,year,authors,abstract,"
        "citationCount,referenceCount,references,"
        "tldr,venue,publicationVenue,externalIds"
    )
    try:
        r = httpx.get(
            f"{SS_BASE}/paper/{paper_id}",
            params={"fields": fields},
            headers=_ss_headers(),
            timeout=25,
        )
    except httpx.TimeoutException:
        return "Error: request timed out."

    if r.status_code == 404:
        return (
            f"Paper '{paper_id}' not found in Semantic Scholar.\n"
            "Check the ID format. For arXiv papers, use 'arXiv:XXXX.XXXXX'."
        )
    if r.status_code == 429:
        return "Rate limited. Wait ~15 seconds and retry."
    if not r.is_success:
        return f"Error {r.status_code}: {r.text[:400]}"

    p = r.json()
    authors = _fmt_authors(p.get("authors", []), max_n=6)

    tldr_obj = p.get("tldr") or {}
    tldr = tldr_obj.get("text", "Not available")

    refs = p.get("references", [])
    ref_lines = []
    for ref in refs[:15]:
        ref_authors = _fmt_authors(ref.get("authors", []), max_n=2)
        ref_lines.append(
            f"  • {ref.get('title', 'Untitled')} "
            f"({ref.get('year', '?')}) — {ref_authors}"
        )
    refs_str = "\n".join(ref_lines) if ref_lines else "  None listed"

    ext_ids = p.get("externalIds") or {}
    arxiv_id = ext_ids.get("ArXiv", "N/A")

    return (
        f"Title:      {p.get('title', 'N/A')}\n"
        f"Year:       {p.get('year', 'N/A')}\n"
        f"Venue:      {p.get('venue') or 'N/A'}\n"
        f"Authors:    {authors}\n"
        f"arXiv ID:   {arxiv_id}\n"
        f"Citations:  {p.get('citationCount', 'N/A')} "
        f"(references {p.get('referenceCount', 'N/A')} papers)\n"
        f"SS ID:      {p.get('paperId', 'N/A')}\n\n"
        f"TL;DR:\n{tldr}\n\n"
        f"Abstract:\n{p.get('abstract', 'Not available')}\n\n"
        f"References (top 15 of {p.get('referenceCount', '?')}):\n{refs_str}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Tool 3 — get_citations
# ══════════════════════════════════════════════════════════════════════════════
@mcp.tool()
def get_citations(paper_id: str, limit: int = 20) -> str:
    """
    Get the list of papers that cite a given paper (forward citation chain).

    Use this to find newer work that builds on a foundational paper, trace
    how an idea has spread through the literature, or discover related work
    that the original authors did not know about.

    Results are returned newest-first when year information is available.

    Args:
        paper_id: Semantic Scholar ID or 'arXiv:XXXX.XXXXX'
        limit:    Maximum number of citing papers to return (default 20, max 500)
    """
    limit = max(1, min(int(limit), 500))
    fields = (
        "citingPaper.paperId,citingPaper.title,citingPaper.year,"
        "citingPaper.authors,citingPaper.citationCount,citingPaper.abstract"
    )
    try:
        r = httpx.get(
            f"{SS_BASE}/paper/{paper_id}/citations",
            params={"fields": fields, "limit": limit},
            headers=_ss_headers(),
            timeout=25,
        )
    except httpx.TimeoutException:
        return "Error: request timed out."

    if r.status_code == 404:
        return f"Paper '{paper_id}' not found. Check the ID format."
    if r.status_code == 429:
        return "Rate limited. Wait ~15 seconds and retry."
    if not r.is_success:
        return f"Error {r.status_code}: {r.text[:400]}"

    data = r.json()
    citations = data.get("data", [])

    if not citations:
        return f"No citing papers found for '{paper_id}' (or paper has zero citations)."

    # sort newest first
    citations.sort(
        key=lambda c: c.get("citingPaper", {}).get("year") or 0,
        reverse=True,
    )

    lines = [f"{len(citations)} citing papers (newest first):\n"]
    for c in citations:
        cp = c.get("citingPaper", {})
        authors = _fmt_authors(cp.get("authors", []))
        abstract_snippet = (cp.get("abstract") or "")[:150]
        abstract_str = f"\n  Abstract: {abstract_snippet}..." if abstract_snippet else ""

        lines.append(
            f"ID: {cp.get('paperId', 'N/A')}\n"
            f"Title: {cp.get('title', 'N/A')}\n"
            f"Year: {cp.get('year', 'N/A')}  |  "
            f"Citations: {cp.get('citationCount', 'N/A')}\n"
            f"Authors: {authors}{abstract_str}"
        )

    return "\n\n---\n\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Tool 4 — query_local_library
# ══════════════════════════════════════════════════════════════════════════════
@mcp.tool()
def query_local_library(query: str, n_results: int = 5) -> str:
    """
    Search the local PDF library using semantic similarity (RAG).

    The library contains ~20 full-text papers on LLM agents and RAG, ingested
    via src/pdf_ingestor.py. This tool returns the most semantically relevant
    passages — ideal for finding specific methods, implementation details,
    experimental results, or failure cases that are not captured in abstracts.

    The similarity score is cosine similarity (0 = unrelated, 1 = identical).

    Args:
        query:     Natural-language search query
        n_results: Number of passages to return (default 5, max 20)
    """
    if _collection is None:
        return (
            "Local library is not available. "
            "Run: python src/pdf_ingestor.py\n"
            f"(Looking for ChromaDB at: {DB_DIR})"
        )

    count = _collection.count()
    if count == 0:
        return (
            "Local library is empty. "
            "Run: python download_papers.py && python src/pdf_ingestor.py"
        )

    n_results = max(1, min(int(n_results), 20, count))

    try:
        results = _collection.query(
            query_texts=[query],
            n_results=n_results,
        )
    except Exception as exc:
        return f"Query failed: {exc}"

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    if not docs:
        return "No relevant passages found for this query."

    lines = [
        f"Top {len(docs)} passages from local library "
        f"({count:,} total chunks indexed):\n"
    ]

    for doc, meta, dist in zip(docs, metas, distances):
        similarity = round(1.0 - dist, 4)
        source = meta.get("source", "unknown")
        page = meta.get("page", "?")
        paper_id = meta.get("paper_id", "")
        header = f"[{source}  /  page {page}]  (similarity: {similarity:.3f})"
        if paper_id:
            header += f"  arXiv:{paper_id}"
        lines.append(f"{header}\n\n{doc}")

    return "\n\n" + ("─" * 70) + "\n\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Prompt 1 — conservative_review
# ══════════════════════════════════════════════════════════════════════════════
@mcp.prompt(
    name="conservative_review",
    description=(
        "Rigorous academic literature review: queries local library first, "
        "then Semantic Scholar; cautious claims with explicit limitations."
    ),
)
def conservative_review(topic: str) -> str:
    """
    Generate a conservative literature review prompt for the given topic.

    Args:
        topic: The research topic or question to review
    """
    return (
        f"{CONSERVATIVE_REVIEW}\n\n"
        f"## Research Topic\n\n{topic}\n\n"
        f"Begin by calling query_local_library to find relevant passages in the "
        f"curated PDF corpus, then supplement with search_papers on Semantic Scholar."
    )


# ══════════════════════════════════════════════════════════════════════════════
# Prompt 2 — exploratory_gaps
# ══════════════════════════════════════════════════════════════════════════════
@mcp.prompt(
    name="exploratory_gaps",
    description=(
        "Forward-looking research gap analysis: searches Semantic Scholar first "
        "for recency, then uses local library for methodological depth. "
        "Produces a replication/extension/evaluation gap taxonomy."
    ),
)
def exploratory_gaps(topic: str) -> str:
    """
    Generate an exploratory research-gap analysis prompt for the given topic.

    Args:
        topic: The research topic or question to investigate
    """
    return (
        f"{EXPLORATORY_GAPS}\n\n"
        f"## Research Topic\n\n{topic}\n\n"
        f"Begin with search_papers to find the most recent work, then call "
        f"get_citations on the top 2-3 papers to trace influence chains, then "
        f"query_local_library for methodological depth."
    )


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    mcp.run(transport="stdio")
