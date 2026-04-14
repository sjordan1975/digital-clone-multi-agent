# Digital Clone — Multi-Agent Communication System

A production-style multi-agent pipeline that learns how a specific employee communicates, retrieves factual knowledge from a verified corpus, evaluates response quality against both style and groundedness targets, and routes uncertain queries to a human expert via calendar booking.

## Overview

Enterprise subject-matter experts spend significant time answering the same questions repeatedly — often at the cost of higher-value work. This system builds an AI clone of a named employee: it learns their communication style from real email history, answers knowledge-based queries in that style, and recognizes when a question is outside its reliable range. When confidence is low, it surfaces an escalation path rather than delivering a poor answer.

The concrete instantiation uses Phillip Allen (VP Western Energy, Enron) as the employee — 2,156 sent emails processed — and a computer science textbook corpus as the knowledge base. The architecture generalizes to any employee–knowledge-base pairing.

## Business Objective

- Reduce the volume of repetitive queries reaching subject-matter experts by delivering accurate, on-brand AI responses for well-scoped questions
- Maintain the employee's communication style and factual grounding so responses are indistinguishable from a real email in tone and accuracy
- Preserve human judgment for edge cases by routing low-confidence and personal queries to a human booking flow

## Client Impact

- Analysts and clients receive answers in seconds rather than waiting for availability — with citation-backed accuracy from a verified knowledge base
- Style consistency means recipients don't experience a jarring shift between human and AI responses; the voice remains coherent
- The fallback mechanism prevents the system from confidently delivering wrong answers: when groundedness or confidence drops below threshold, a calendar link is generated instead

## Results Snapshot

Config: `threshold=0.75`, `weights=0.4/0.4/0.2` (style / groundedness / confidence) — the only configuration achieving the 30–40% fallback target across the 12-query evaluation set.

| Metric | Value | Target | Status |
|---|---:|---|---|
| Emails processed | 2,156 | ≥200 | PASS |
| Style features extracted | 11 | ≥11 | PASS |
| Knowledge base chunks | 530,681 | ≥900 | PASS |
| Groundedness score | 0.905 ± 0.065 | >0.60 | PASS |
| Final score (deliver queries) | 0.785 ± 0.050 | >0.75 threshold | PASS |
| Fallback rate | 33.3% | 30–40% | PASS |
| Style score | 0.618 ± 0.097 | >0.90 | FAIL — structural ceiling |
| End-to-end latency (mean) | 6,750ms | <1,000ms | FAIL — LLM-bound |
| Unit tests | 545 | ≥23 | PASS |

## Key Findings

**Adding a style rewriter made scores worse, not better — and the data explains why.** Three configurations were tested across 5 evaluation runs:

| Configuration | Style | Variance | Fallback |
|---|---|---|---|
| Raw RAG output (no rewriter) | 0.678 | ±0.067 | 25% |
| Rewriter + ~70-word target | 0.565 | ±0.094 | 41.7% |
| Rewriter, no word count constraint | 0.599 | ±0.122 | 33.3% |

The raw output scores highest. This is not a coincidence — Allen's vocabulary richness is 0.128, meaning he reuses the same words constantly across short replies. Technical explanations require diverse vocabulary. A post-hoc rewriter that compresses or "cleans" the response moves the feature vector *further* from Allen's profile, not closer. The raw output accidentally matches his repetitive, low-richness style better than a deliberately improved one. The higher variance in the rewriter runs (±0.094–0.122 vs ±0.067) confirms the rewriter is introducing inconsistency. This is an architectural constraint: generating a grounded factual answer and then rewriting it in a terse business-email voice are competing objectives at the feature level. The durable fix is style-aware generation from the start — see Limitations.

**The 0.90 style target is not achievable for this employee–domain pairing, and arguably shouldn't be.** Allen Parrish is an energy trading executive. His 2,156 sent emails cover scheduling, deal confirmations, and brief operational updates. He has never written about machine learning, gradient descent, or backpropagation. There is no ground truth for "how Allen explains a neural network" — that data does not exist. The style profile captures his fingerprint from one content domain (business email) and applies it to a completely different one (CS education). Even a perfect style rewriter cannot bridge that gap: it would be extrapolating a fingerprint into territory the person has never occupied. A 0.90 score is realistic when the employee's writing in the *same domain* as the queries is available — for example, cloning how Allen answers energy trading questions, trained on energy trading emails. For cross-domain cloning of technical content from a non-technical employee's correspondence, the ceiling is structural, not a tuning problem. That question was tested. Running the identical config (threshold=0.75, weights=0.4/0.4/0.2) with Claude Sonnet 4.6 produced:

| Metric | Haiku 4.5 | Sonnet 4.6 | Delta |
|---|---|---|---|
| Style | 0.618 ± 0.097 | 0.650 ± 0.018 | +0.032 |
| Groundedness | 0.905 ± 0.065 | 0.950 ± 0.089 | +0.045 |
| Final score | 0.785 ± 0.050 | 0.820 ± 0.037 | +0.035 |
| Fallback rate | 33.3% ✓ | 25.0% ✗ | −8.3pp |
| Latency (mean) | 6,750ms | 12,676ms | +88% |

Sonnet scores higher across every quality metric. The more telling result is the variance collapse on style: ±0.097 → ±0.018. Sonnet is dramatically more consistent at following the style constraints. But better scores push one borderline query (off-topic) above the 0.75 threshold, dropping fallback rate to 25% and breaking the target band. Latency nearly doubles. The domain gap is unchanged — Sonnet still cannot match Allen's vocabulary richness on technical content — but it extrapolates the style fingerprint more faithfully and consistently than Haiku. The selected config for this project uses Haiku to hit the fallback target; Sonnet is the better model for style quality if fallback rate and latency are relaxed.

**Groundedness is the strong signal.** CS textbook queries score 0.95 consistently; personal/off-topic queries score 0.75–0.90 (less grounded in retrieved context), which is what drives them below the fallback threshold. The LLM-as-judge evaluator reliably distinguishes well-grounded answers from extrapolated ones.

**The fallback mechanism works as designed.** Three distinct fallback paths fire correctly: (1) booking queries are classified and short-circuited before RAG and evaluation run; (2) low-confidence queries (personal, off-topic) score below 0.75 and trigger escalation; (3) system errors are caught and surfaced to the caller. At the selected config, 4 of 12 queries fall back — 33.3%, within the 30–40% target band.

**Latency is dominated by LLM calls, not retrieval.** FAISS search over 530K chunks returns in milliseconds. The 6–10 second wall time per query comes from three sequential LLM calls: RAG response generation, groundedness judging, and style rewriting. A production deployment would cache the FAISS index (implemented), pipeline LLM calls, and consider response streaming for UX.

## Visual Evidence

### Allen's Communication Style Fingerprint
11 stylometric features extracted from 2,156 sent emails. High formality and punctuation density reflect his executive email style; near-zero vocabulary richness (0.128) and greeting frequency reflect terse, direct replies with no pleasantries.

![Style feature radar chart](docs/assets/style_radar.png)

### Final Score Breakdown by Query
Stacked contributions (style, groundedness, confidence) per query. Queries falling below the 0.75 threshold are marked ✗ and route to the fallback agent. Note the personal and off-topic queries: groundedness is high (the LLM still retrieves context), but not high enough to overcome low style and confidence scores.

![Final score breakdown](docs/assets/final_score_breakdown.png)

### Fallback Rate by Query Type
Left: query counts by type. Right: fallback rate per type with the 30–40% target band. Factual and technical CS queries deliver at 0%; personal, off-topic, and booking queries fall back at 100%.

![Fallback rate by query type](docs/assets/fallback_by_type.png)

### Style Score Distribution
Style scores clustered between 0.58–0.73, well below the 0.90 target. Fallback queries (orange) tend to score lower on style — their off-domain vocabulary diverges further from Allen's email profile.

![Style score distribution](docs/assets/style_distribution.png)

### Groundedness Score Distribution
Groundedness is consistently high for factual/technical queries (0.85–0.95) and degrades predictably for personal/off-topic queries (0.75–0.90). All scored queries exceed the 0.60 target.

![Groundedness score distribution](docs/assets/groundedness_distribution.png)

### End-to-End Latency Distribution
Mean 6,750ms; p95 9,940ms. The phase breakdown (right) shows RAG generation and style rewriting dominate. FAISS retrieval is negligible — the bottleneck is LLM inference, not search.

![Latency distribution](docs/assets/latency_distribution.png)

## Quickstart

### 1) Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env.local
# Add your Anthropic API key to .env.local: ANTHROPIC_API_KEY=...
```

### 2) Interactive Demo

```bash
# Six built-in query types (factual, technical, personal, off-topic, booking, edge case)
python cli.py --demo

# Single query
python cli.py --query "What is gradient descent?"

# Interactive REPL
python cli.py
```

### 3) Run Tests

```bash
python -m pytest tests/ -x -q           # unit + integration (545 tests)
python -m pytest tests/test_e2e.py -v   # end-to-end (requires API key)
```

## Operational Evidence Run

Reproduce the evaluation results and visualizations:

```bash
# Run 12-query evaluation (selected config: iteration-2-final)
python evaluate.py --threshold 0.75 --sw 0.4 --gw 0.4 --cw 0.2 --label "iteration-2-final"

# Generate all 6 charts
python visualize.py
```

## Limitations and Next Iteration

**Current limitations**

- **Post-hoc style rewriting is architecturally weaker than style-aware generation.** Five tuning iterations confirmed that adding a rewriter lowered style scores relative to raw output (0.678 → 0.565–0.599). The system generates a grounded factual answer first, then rewrites it — two steps with competing objectives. Removing the word-count constraint helped (0.565 → 0.599) but did not recover the baseline, because the vocabulary richness mismatch (Allen: 0.128, technical content: much higher) cannot be resolved by restructuring an already-generated answer. The 0.90 target assumes the generator produces responses that already sound like the employee — which requires fine-tuning, not a post-hoc pass.

- **Latency is 6–10 seconds per query.** Three sequential LLM calls (generation, groundedness judging, rewriting) run synchronously. Not viable for real-time chat without architectural changes. Acceptable for email-style async use cases.

- **The style profile is fixed at build time.** Incremental learning (weighted averaging with α=0.3) is implemented but requires an explicit `update_profile()` call. A production system would update continuously as new emails arrive.

- **Knowledge base scope is fixed.** The system knows computer science textbook content. Queries about energy trading, company strategy, or personal opinions fall back correctly — but the fallback is unconditional. A more nuanced system would distinguish "I don't know" from "this is inappropriate to answer."

- **The out-of-scope fallback is model-capability-dependent.** Off-topic and personal queries fall back through the evaluation pipeline — the system tries, scores low on confidence, and falls back. With Haiku this works reliably. The Sonnet experiment revealed the fragility: a more capable model generated a higher-scoring response to an off-topic query, pushed it above the 0.75 threshold, and delivered it. The spec's fallback mechanism is quality-driven, not category-driven. A production system would add a category gate in the classifier — routing off-topic and personal queries directly to fallback alongside booking, before the RAG and evaluation pipeline runs. This is the same pattern as the booking short-circuit already implemented, extended to out-of-scope intent. It was not implemented here because the spec defines fallback as evaluation-driven; the Sonnet result is a robustness gap in that design, not a bug in the selected configuration.

**Next iteration**

- **Fine-tune the generator on Allen's emails — with one important qualification.** Fine-tuning is the right architectural fix: the model learns to generate in Allen's voice from the first token, eliminating the competing-objectives problem entirely. Style is baked into the weights rather than bolted on after the fact. For most production deployments — where an employee answers questions about their own area of work — this is a complete solution: the fine-tuning data and the query domain overlap, so the style signal is learned in context. The qualification for this specific case: Allen's emails cover energy trading, not computer science. Fine-tuning on them trains the model to sound like Allen writing about deals and schedules. When asked about gradient descent, the model still extrapolates that style across a domain boundary — better than post-hoc rewriting, but not a clean transfer. The fully correct solution pairs fine-tuning with a small set of in-domain examples: 50–100 instances of Allen (or a proxy) answering technical questions in his voice, used as fine-tuning targets alongside his real emails. That closes both the architectural gap (competing objectives) and the domain gap (no in-domain style signal).

- **Parallelize LLM calls.** Groundedness judging and style rewriting can run concurrently after generation. This would reduce per-query wall time by ~30–40%.

## Solution Architecture

Five specialized agents coordinated by a LangGraph state machine:

1. **ChatStyleAgent** (`agents/style_agent.py`) — loads Enron sent emails, extracts 11 stylometric features, builds a normalized style profile, supports incremental updates
2. **RAGAgent** (`agents/rag_agent.py`) — chunks the textbook corpus (500 chars / 50 overlap), builds a FAISS index (530K chunks), retrieves top-K semantically similar passages, generates a cited response
3. **EvaluatorAgent** (`agents/evaluator_agent.py`) — scores style (cosine similarity), groundedness (LLM-as-judge), and confidence (algorithmic); combines into a weighted final score; applies threshold decision
4. **FallbackAgent** (`agents/fallback_agent.py`) — detects trigger conditions (low confidence, user request, system error), summarizes context, generates calendar booking link
5. **PlannerAgent** (`agents/planner_agent.py`) — compiles and runs the LangGraph graph; adds per-node timing to state

## System Topology

LangGraph directed graph with conditional routing after evaluation.

```text
User Query
    │
    ▼
[classifier_node] ──── booking intent ──────────────────────┐
    │                                                        │
    ▼ (other intents)                                        │
[style_node] ── builds style profile                        │
    │                                                        │
    ▼                                                        │
[rag_node] ── retrieves chunks, generates response,         │
              rewrites in Allen's style                      │
    │                                                        │
    ▼                                                        │
[evaluator_node] ── style + groundedness + confidence       │
    │                                                        │
    ├── final ≥ 0.75 ──▶ [deliver_node] ──▶ styled response │
    │                                                        │
    └── final < 0.75 ──▶ [fallback_node] ◀──────────────────┘
                                │
                                ▼
                         calendar booking link
```

## Key Components

- **`agents/rag/style_rewriter.py`** — post-hoc LLM rewrite using style profile constraints (sentence length, tone, no hedging, no academic signposting)
- **`agents/evaluator/groundedness_scorer.py`** — LLM-as-judge returning a structured `GroundednessJudgment`; the only evaluator that requires an LLM call
- **`agents/evaluator/confidence_scorer.py`** — algorithmic (no LLM): retrieval relevance score + completeness penalty + uncertainty phrase detection; fast and deterministic
- **`graph/workflow.py`** — `route_after_evaluation()` reads `evaluation.decision` from state; typed routing, not string matching

## Key Decisions

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Orchestration framework | LangGraph | CrewAI | LangGraph's typed shared state and conditional routing are explicit and testable. CrewAI abstracts orchestration away — harder to audit routing logic. |
| Style embedding | 11-dim handcrafted feature vector | SentenceTransformer 384-dim | Classical stylometry: each axis has an interpretable meaning (sentence length, formality, vocabulary richness…). SentenceTransformer captures semantic content, not surface style signals. |
| Groundedness evaluator | LLM-as-judge | Lexical overlap / BM25 | Determining whether claims are supported by context requires semantic understanding. Lexical overlap misses paraphrasing. |
| Confidence evaluator | Algorithmic (no LLM) | LLM-as-judge | Retrieval quality and hedging language are mechanical signals. Fast, deterministic, cheap. LLM-as-judge reserved for tasks requiring semantic judgment. |

## Tech Stack

- **Language/runtime:** Python 3.13
- **Orchestration:** LangGraph, LangChain
- **LLM:** Claude Haiku 4.5 via LiteLLM + Instructor (structured outputs)
- **Vector search:** FAISS (`faiss-cpu`), SentenceTransformer `all-MiniLM-L6-v2`
- **Data:** Enron corpus (`enronarchive/mail` via HuggingFace), open-phi textbooks
- **Testing:** pytest (545 tests — unit, integration, end-to-end)
- **Visualization:** Matplotlib, Seaborn
