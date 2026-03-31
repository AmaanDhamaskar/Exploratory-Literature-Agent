# Writeup — Agentic AI Assignment

**Name:** Mohammed Amaan Dhamaskar
**Date:** 2026-03-30
**Agent built:** Literature review agent for identifying emerging research directions —
combines Semantic Scholar API search with local RAG over ~20 full-text papers on
LLM agents and retrieval-augmented generation.

---

## Part 2: Task Analysis

**Research question / task:**

> "What are the emerging research trajectories in agentic RAG systems that combine
> autonomous tool use with retrieval-augmented generation, and what gaps remain
> unaddressed?"

This question was chosen because it sits at the intersection of the two information
sources the agent has access to — the local corpus covers the foundational papers
(ReAct, Toolformer, RAG), while Semantic Scholar can surface the most recent work
that has built on them. It is also specific enough that a shallow search (typing
the phrase into Google Scholar) would return the top-10 most-cited papers without
revealing how the field is diverging.

---

### Depth beyond surface-level search

The most valuable contribution came from chaining `search_papers` with
`get_citations`. Searching for "agentic RAG tool use" on Semantic Scholar returns
the obvious foundational papers (ReAct, Self-RAG, Toolformer) — the same results
a human would find in five minutes. However, calling `get_citations` on ReAct
(arXiv:2210.03629) returned 20 citing papers sorted by year, which revealed three
distinct branches that have emerged from the same root:

1. **Reasoning depth improvements** — Tree of Thoughts, Reflexion
2. **Evaluation infrastructure** — AgentBench, WebArena
3. **Domain-specific application** — CodeAct (code agents), WebAgent (browser agents)

This branching structure is invisible when searching by keyword because each branch
uses different terminology. "Tree of Thoughts" does not contain the word "retrieval";
"CodeAct" does not contain "RAG." A keyword-only search would miss all of them. The
citation chain traversal surfaced them automatically.

The agent did miss one important direction: work on *long-context alternatives to RAG*
(papers exploring whether sufficiently large context windows might replace retrieval).
These papers avoid the term "RAG" entirely and would require a separate search seeded
with different keywords. This is a genuine coverage gap that a human reviewer would
catch via domain knowledge but the agent missed.

---

### At least one failure

The most significant failure occurred during synthesis. After retrieving passages
from the local library, Claude produced this sentence in its final review:

> "Both ReAct and Self-RAG address retrieval failure through query reformulation —
> reformulating the search when results are irrelevant."

This is factually wrong. ReAct uses explicit chain-of-thought reasoning to reformulate
queries when searches fail, but Self-RAG uses a completely different mechanism: it
generates special critique tokens ([IsRel], [IsSup]) at inference time to gate whether
a retrieved passage is used *at all* — it does not reformulate the query. Self-RAG's
approach to failure is *rejection* (don't use this passage), not *recovery*
(try again with a better query). The two mechanisms are architecturally distinct.

The synthesis failed because both papers discuss "handling irrelevant results," and
the passages retrieved from the local library were adjacent in the vector space, so
the model blended their mechanisms into a single description. The error was caught
only because the local library passage from Self-RAG page 3 explicitly said "the
decision is made at inference time via token prediction rather than through explicit
programmatic logic" — which contradicted the synthesis. But this passage was result #2;
if only the top result had been retrieved, the error would have gone undetected.

This illustrates a specific failure mode of RAG-based agents: **semantic proximity
does not imply mechanistic similarity.** Two papers can discuss the same phenomenon
in similar language while implementing it in completely different ways. The agent
reliably retrieves relevant text but does not reliably distinguish between papers
that use the same vocabulary for different mechanisms. For real research, this system
would require human verification of every cross-paper synthesis claim.

---

## Part 3: Reflection

### 3.1 Build process

**Major design decision: chunking strategy**

The most consequential design choice was how to split PDF pages into retrieval
units. Three options were considered:

1. Fixed-character windows (e.g., 500 chars with 100-char overlap)
2. Fixed-token windows (e.g., 128 tokens)
3. Paragraph-boundary splitting with target character budget

Option 1 is the simplest and most common, but it frequently cuts mid-sentence —
the retrieved chunk begins "...and therefore the model cannot recover from" with
no context for what "the model" refers to. This is not a retrieval failure but a
*comprehension* failure: the chunk is semantically incomplete.

Paragraph-boundary splitting was chosen because academic papers have natural
paragraph structure that corresponds to coherent arguments. A paragraph that
describes one ablation result stays together; two unrelated paragraphs do not get
merged. The trade-off is variable chunk size: some paragraphs are 200 characters,
others are 1,200. The implementation handles this by merging short paragraphs
into the current chunk until a target budget is reached, then starting a new
chunk with a sentence-level overlap from the previous one.

In practice this produced more useful retrieved passages — the similarity score
correlated better with actual relevance when chunks were semantically coherent.
The alternative (fixed windows) would likely have required tuning the window size
per paper type, which adds complexity without clear benefit.

**What Claude got right on the first try**

The Semantic Scholar API integration was correct immediately. The fields parameter
format, the paper ID formats (including `arXiv:XXXX.XXXXX` as a prefix), and the
citations endpoint path were all generated accurately without any correction needed.
The error handling (429 rate limiting, 404 not found, timeout) was also correctly
implemented from the first draft.

**Where iteration was required**

The ChromaDB embedding function setup required several rounds of correction.
The initial draft used `chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction`
with no `normalize_embeddings` argument, which caused the cosine distance values
to fall outside the [0, 1] range (some distances were reported as greater than 1,
making the "similarity = 1 - distance" formula return negative numbers). Adding
`normalize_embeddings=True` fixed this. The root cause was that ChromaDB's default
HNSW space for cosine distance assumes unit-norm vectors, which requires the
embedding function to normalize before indexing.

---

### 3.2 System prompt engineering

**Two variants implemented**

**`conservative_review`** instructs Claude to:
1. Query the local library *first* before external search
2. Require three independent sources before asserting consensus
3. Explicitly flag findings as "preliminary" when evidence is thin
4. Produce a structured review with a mandatory Limitations section

**`exploratory_gaps`** instructs Claude to:
1. Search Semantic Scholar *first* for recency, then trace citation chains
2. Query the local library second, for methodological depth
3. Produce a three-category gap taxonomy (replication / extension / evaluation)
4. Label speculative connections as hypotheses rather than findings

The two prompts produce observably different tool-call sequences. Under
`conservative_review`, Claude almost always calls `query_local_library` as its
first tool and uses external search only to supplement. Under `exploratory_gaps`,
Claude's first call is consistently `search_papers`, and it makes twice as many
`get_citations` calls (to trace influence chains).

**Which produced better output**

"Better" is defined here as: *accurately attributed claims, with no cross-paper
conflation errors, and at least one insight not obtainable from abstracts alone.*

By this definition, **`conservative_review` produced fewer attribution errors.**
Its requirement for three independent sources before asserting consensus prevented
the Self-RAG / ReAct conflation failure from appearing in the final output — because
the conservative prompt flagged the mechanism description as "preliminary (two
sources)" rather than asserting it as established fact.

However, **`exploratory_gaps` produced more actionable research directions.** The
gap taxonomy it generates — replication gap, extension gap, evaluation gap — is a
structured output that directly answers the question of where to focus future
work. The conservative review's "Open Questions" section listed similar gaps but
in prose form that required more interpretation.

The practical conclusion: use `conservative_review` when the deliverable is a
literature review for a paper or grant proposal (accuracy matters most), and use
`exploratory_gaps` when the goal is to plan a new research project (actionability
matters most).

---

### 3.4 Architecture limitations

**What would need to change for a real workflow**

The most significant limitation is that the chunking pipeline discards document
structure. When pypdf extracts text, figures, tables, and captions are either
omitted or extracted as disconnected text strings. A paper that presents its
main result as a table (e.g., "Table 2: Performance on HotpotQA") will have that
result entirely missing from the vector database — only the text discussing the
table will be indexed, not the numbers themselves.

For a real literature review workflow this is serious: quantitative results, the
most verifiable claims in a paper, are exactly what gets lost. Fixing this would
require a layout-aware PDF parser (pdfplumber with bounding-box extraction, or a
document AI model like LayoutLMv3) that identifies and separately indexes tables,
figures, and captions with their associated text context.

The second limitation is the static corpus. The local library contains ~20 papers
selected at the time of setup. Any paper published after the corpus was built is
invisible to the RAG component. A real system would need either periodic re-ingestion
from a curated feed (e.g., arXiv RSS + Semantic Scholar alerts) or an API-only mode
where local retrieval is supplemented by live document fetching.

**Limits of RAG-based agents not anticipated before building**

The most surprising finding was that *semantic similarity is not the same as
logical compatibility*. Two passages can score high similarity against a query
because they use similar vocabulary, while actually making contradictory claims
about different systems. The vector database has no representation of *which
paper* a claim belongs to when computing similarity — it only knows that a chunk
of text is semantically close to the query. This means the agent can confidently
retrieve two passages that contradict each other and synthesize them into a single
claim that is false about both.

The standard mitigation — increasing `n_results` and letting the model distinguish
— helps but does not eliminate the problem. A human reader would catch the
contradiction because they would recognize "Self-RAG" and "ReAct" as different
systems. The language model sometimes does too, but not consistently. This suggests
that RAG-based agents are more reliable for *information retrieval* (find the paper
that discusses X) than for *knowledge synthesis* (what is the current state of
understanding of X across papers). The second task requires reasoning about
provenance — tracking which claim comes from which paper and whether two claims
are compatible — that flat vector retrieval does not naturally support.
