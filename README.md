# Literature Review Agent

An MCP server for Claude Code that identifies emerging research directions by combining live Semantic Scholar search with local RAG over a curated PDF corpus.

## What it does

Given a seed topic or research question, the agent:
1. Searches Semantic Scholar for recent and highly-cited papers
2. Traces forward citation chains to map how subfields are evolving
3. Retrieves specific passages from ~20 full-text local PDFs for methodological depth
4. Synthesizes findings into research gaps and future trajectories

## Setup

```bash
pip install -r requirements.txt
python download_papers.py        # download ~20 arXiv PDFs (~5 min)
python src/pdf_ingestor.py       # embed + index into ChromaDB (~10 min)
claude mcp add literature-review -- python src/mcp_server.py
```

## Tools

| Tool | Description |
|------|-------------|
| `search_papers` | Keyword/question search on Semantic Scholar |
| `get_paper_details` | Full abstract, references, and TL;DR for a paper |
| `get_citations` | Forward citation chain — who built on this paper? |
| `query_local_library` | Semantic search over full-text local PDFs (RAG) |

## Prompt Modes

Select a mode in Claude Code when starting a review:

- **`conservative_review`** — queries local library first, requires multiple sources per claim, outputs a structured review with a Limitations section
- **`exploratory_gaps`** — searches externally first, traces citation chains, outputs a replication / extension / evaluation gap taxonomy

## API KEY

Set `SEMANTIC_SCHOLAR_API_KEY` in your environment.
