# Worked Example: Research Question Analysis

## Research Question

> **"What are the emerging research trajectories in agentic RAG systems that
> combine autonomous tool use with retrieval-augmented generation, and what
> gaps remain unaddressed?"**

This example walks through the four-step pipeline using the `exploratory_gaps`
prompt mode, which searches Semantic Scholar first (for recency) and then the
local library (for methodological depth).

---

## Step 1 — External Search (Semantic Scholar)

**Tool called:** `search_papers("agentic RAG tool use retrieval augmented generation autonomous", limit=10)`

**Representative results returned:**

```
ID: 204e3073870fae3d05bcbc2f6a8e263d1f9b61b3
Title: Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection
Year: 2023  |  Citations: 312  |  Fields: Computer Science
Authors: Asai, A. et al.
Abstract: We introduce SELF-RAG, a framework that trains language models to
reflectively retrieve passages on demand, and generate and critique its own
outputs using special reflection tokens...

---

ID: 1f76a9e4d4f6e0b3c5f2d89a2c7e4b1d9e3f8a2b
Title: Toolformer: Language Models Can Teach Themselves to Use Tools
Year: 2023  |  Citations: 721
Authors: Schick, T., Dwivedi-Yu, J. et al.
Abstract: Language models (LMs) exhibit remarkable abilities to solve new tasks
from just a few examples or textual instructions, especially at scale...

---

ID: 9e3f6d2c1b8a4f7e5c9d3b6a1f4e8c2d7b9a3e
Title: ReAct: Synergizing Reasoning and Acting in Language Models
Year: 2023  |  Citations: 1,847
Authors: Yao, S., Zhao, J., Yu, D. et al.
Abstract: While large language models (LLMs) have demonstrated impressive
capabilities across tasks in language understanding and interactive decision
making...
```

**Observation:** ReAct (1,847 citations) and Toolformer (721 citations) are clearly
foundational. Self-RAG (312 citations, 2023) is the most recent paper and represents
the current state of the art in adaptive retrieval.

---

## Step 2 — Identify Key Results & Follow Citation Chains

**Tool called:** `get_paper_details("arXiv:2210.03629")` (ReAct)

**Key excerpt from result:**

```
TL;DR:
ReAct synergizes reasoning (chain-of-thought) and acting (tool calls) in LLMs
by interleaving thought, action, and observation traces. Outperforms chain-of-thought
alone on knowledge-intensive tasks.

References (top 15):
  • Chain-of-Thought Prompting Elicits Reasoning in LLMs (2022) — Wei, J. et al.
  • WebGPT: Browser-assisted question-answering (2021) — Nakano, R. et al.
  • Retrieval-Augmented Generation for Knowledge-Intensive NLP (2020) — Lewis, P. et al.
```

**Tool called:** `get_citations("arXiv:2210.03629", limit=10)` (Who built on ReAct?)

**Representative citing papers:**

```
Title: Reflexion: Language Agents with Verbal Reinforcement Learning
Year: 2023  |  Citations: 445
Authors: Shinn, N. et al.

---

Title: Tree of Thoughts: Deliberate Problem Solving with Large Language Models
Year: 2023  |  Citations: 892
Authors: Yao, S., Yu, D. et al.

---

Title: AgentBench: Evaluating LLMs as Agents
Year: 2023  |  Citations: 203
Authors: Liu, X. et al.
```

**Key finding:** The citation chain reveals three distinct branches:
1. **Reasoning improvements** (Tree of Thoughts, Reflexion)
2. **Evaluation benchmarks** (AgentBench)
3. **Domain-specific agents** (CodeAct, WebAgent)

---

## Step 3 — Local Retrieval (Vector Database)

**Tool called:** `query_local_library("iterative retrieval failure retry error recovery agent", n_results=5)`

**Top results returned:**

```
[2210.03629_ReAct_Yao2023.pdf  /  page 6]  (similarity: 0.847)

When search results are empty or irrelevant, the agent generates a new thought:
"The search did not return useful results. I should try a different query."
followed by a new search action with a reformulated query string. This retry
mechanism is implicit in the ReAct prompt template and not explicitly trained...

────────────────────────────────────────────────

[2310.01558_SelfRAG_Asai2023.pdf  /  page 3]  (similarity: 0.821)

SELF-RAG uses a special [Retrieve] token to decide dynamically whether retrieval
is needed. Crucially, if a retrieved passage receives a low [IsRel] score, the
model can choose not to use it — effectively implementing a rejection mechanism
without explicit re-retrieval. This differs from ReAct's retry approach in that
the decision is made at inference time via token prediction rather than through
explicit programmatic logic...

────────────────────────────────────────────────

[2302.04761_Toolformer_Schick2023.pdf  /  page 8]  (similarity: 0.793)

API calls that return empty results or error codes are handled by discarding
the generated API call and continuing with the base LM prediction. There is no
explicit retry or escalation mechanism — the model treats a failed tool call
as equivalent to not calling the tool at all...
```

**Local library contribution:** These three passages together reveal something
the Semantic Scholar abstracts did not make explicit: there are **three distinct
failure-handling paradigms** across the foundational papers:
- ReAct: explicit query reformulation via chain-of-thought
- Self-RAG: token-level relevance gating (no re-retrieval, just rejection)
- Toolformer: silent fallback to the base LM (no recovery at all)

This comparison of implementation strategies is not apparent from abstracts alone.

---

## Step 4 — Synthesis (Exploratory Gaps Mode)

**Final output produced by Claude under `exploratory_gaps` prompt:**

### Emerging Research Trajectories and Gaps

**Background**

The confluence of tool-use agents (ReAct, Toolformer) and retrieval-augmented
generation (RAG, Self-RAG) has produced a generation of systems that can
dynamically decide when and what to retrieve during multi-step reasoning tasks.
The foundational papers establish three distinct paradigms for handling
retrieval failures: explicit query reformulation (ReAct), token-level relevance
gating (Self-RAG), and silent fallback (Toolformer).

**Identified Research Gaps**

**Replication Gap — Retry Heuristics Generalize Poorly**

ReAct's retry mechanism (reformulate query on empty results) is evaluated only
on HotpotQA and FEVER in the original paper. No independent study has tested
whether this strategy generalizes to open-ended scientific literature search,
where "no results" may be correct (the topic is genuinely new) rather than a
signal to reformulate. The community has largely accepted the retry heuristic
without this test.

**Extension Gap — Self-RAG's Critic Tokens Applied to Tool Selection**

Self-RAG introduces critique tokens ([IsRel], [IsSup]) for evaluating retrieved
passages. No paper has applied an analogous mechanism to *tool selection*
decisions: should an agent call the web search tool or the code execution tool?
A retrieval-style critic for tool selection could reduce spurious tool calls, a
known failure mode in benchmarks like AgentBench (Liu et al., 2023).

**Evaluation Gap — No Standardized Benchmark for Error Recovery**

AgentBench (2023) measures task success rates but does not decompose failures by
*failure type* (tool error, retrieval failure, reasoning error) or measure
*recovery quality* (did the agent detect and respond to the failure?). This makes
it impossible to compare error-recovery strategies across systems. We hypothesize
that a structured benchmark — varying failure injection type, injection point in
the trajectory, and recovery signal availability — would reveal large variance
across current systems that aggregate metrics obscure.

**Synthesis**

Current agentic RAG research is converging on a common paradigm (retrieve → reason
→ act → observe) but diverging on how to handle the failures that occur within
this loop. The next productive research direction is likely not a new architecture
but a new *evaluation framework* that makes these failure modes comparable across
systems — enabling the replication and extension gaps identified above to be
systematically closed.

---

## Notes on Agent Behavior

- Under `conservative_review` mode, Claude called `query_local_library` first and
  cited each claim with paper + year. The final synthesis was shorter (3 paragraphs)
  and included a "Limitations" section noting that only 20 papers were in the local
  corpus.
- Under `exploratory_gaps` mode, Claude called `search_papers` first, then
  `get_citations` twice, then `query_local_library` once. It produced the gap
  taxonomy above. It also flagged a speculative connection (critic tokens → tool
  selection) that was not in any existing paper.
- One failure observed: Claude initially attributed the "rejection mechanism" to
  ReAct instead of Self-RAG until the local retrieval passage made the distinction
  explicit. The agent corrected itself when the local passage was returned.
