#!/usr/bin/env python3
"""
Download ~20 arXiv papers on LLM agents and RAG to the ./papers directory.

Usage:
    python download_papers.py

The script is idempotent — it skips files that already exist.
arXiv rate-limits aggressive downloads, so a 2-second delay is inserted
between requests.
"""

import sys
import time
import pathlib
import httpx

# 20 well-known papers on LLM agents and retrieval-augmented generation
PAPERS = [
    # --- Retrieval-Augmented Generation ---
    ("2005.11401", "RAG_Lewis2020"),
    ("2312.10997", "RAG_Survey_Gao2024"),
    ("2301.12652", "REPLUG_Shi2023"),
    ("2310.11511", "RA-DIT_Lin2023"),
    ("2310.01558", "SelfRAG_Asai2023"),
    # --- Reasoning and Tool Use ---
    ("2210.03629", "ReAct_Yao2023"),
    ("2201.11903", "ChainOfThought_Wei2022"),
    ("2302.04761", "Toolformer_Schick2023"),
    ("2205.01068", "MRKL_Karpas2022"),
    ("2204.01691", "SelfAsk_Press2022"),
    # --- Autonomous Agents ---
    ("2303.17580", "HuggingGPT_Shen2023"),
    ("2305.15334", "Voyager_Wang2023"),
    ("2309.07864", "MetaGPT_Hong2023"),
    ("2305.13048", "CAMEL_Li2023"),
    ("2303.11366", "SelfRefine_Madaan2023"),
    # --- Agent Evaluation and Benchmarks ---
    ("2308.03688", "AgentBench_Liu2023"),
    ("2310.06825", "OpenAgents_Xie2023"),
    ("2305.06983", "PlanAndSolve_Wang2023"),
    # --- Foundations ---
    ("2303.08774", "GPT4_TechnicalReport_OpenAI2023"),
    ("2307.09288", "Llama2_Touvron2023"),
]

OUTPUT_DIR = pathlib.Path("papers")
ARXIV_PDF_URL = "https://arxiv.org/pdf/{arxiv_id}.pdf"


def download_paper(arxiv_id: str, label: str, session: httpx.Client) -> bool:
    dest = OUTPUT_DIR / f"{arxiv_id}_{label}.pdf"
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"  [skip]     {dest.name}")
        return True

    url = ARXIV_PDF_URL.format(arxiv_id=arxiv_id)
    print(f"  [download] {url}")

    try:
        with session.stream("GET", url, follow_redirects=True, timeout=90) as r:
            if r.status_code == 429:
                print(f"             rate-limited (429) — waiting 30 s")
                time.sleep(30)
                return False
            if r.status_code != 200:
                print(f"             HTTP {r.status_code} — skipping")
                return False

            content_type = r.headers.get("content-type", "")
            if "html" in content_type:
                print(f"             got HTML instead of PDF (arXiv redirect?) — skipping")
                return False

            with open(dest, "wb") as f:
                for chunk in r.iter_bytes(chunk_size=16_384):
                    f.write(chunk)

        size_kb = dest.stat().st_size // 1024
        print(f"             saved {dest.name} ({size_kb} KB)")
        return True

    except httpx.TimeoutException:
        print(f"             timed out — skipping")
        return False
    except Exception as e:
        print(f"             error: {e} — skipping")
        return False


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Downloading {len(PAPERS)} papers to ./{OUTPUT_DIR}/\n")

    failed: list[str] = []
    with httpx.Client(
        headers={"User-Agent": "LitReviewAgent/1.0 (research; contact: student)"},
    ) as session:
        for i, (arxiv_id, label) in enumerate(PAPERS, 1):
            print(f"[{i:2d}/{len(PAPERS)}] arXiv:{arxiv_id}  {label}")
            ok = download_paper(arxiv_id, label, session)
            if not ok:
                failed.append(arxiv_id)
            # polite delay between requests
            if i < len(PAPERS):
                time.sleep(2.0)

    print(f"\n{'='*60}")
    pdfs = list(OUTPUT_DIR.glob("*.pdf"))
    print(f"Downloaded: {len(pdfs)} PDFs in {OUTPUT_DIR}/")
    if failed:
        print(f"Failed ({len(failed)}): {', '.join(failed)}")
        print("You can retry by deleting the partial files and re-running.")
    else:
        print("All papers downloaded successfully.")
    print("\nNext step: python src/pdf_ingestor.py")


if __name__ == "__main__":
    main()
