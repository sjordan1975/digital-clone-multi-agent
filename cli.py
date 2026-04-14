"""Interactive CLI demo for the Digital Clone multi-agent system.

Demonstrates Phillip Allen's digital clone responding to diverse query types
through a 5-agent LangGraph pipeline: style learning, RAG knowledge retrieval,
quality evaluation, fallback detection, and response delivery.

Usage:
    python cli.py --demo          Run 6 pre-loaded demo queries and exit
    python cli.py --query "..."   Run a single query and exit
    python cli.py                 Interactive REPL (enter queries one by one)

Pipeline bootstrap (one-time, cached after first run):
    - Loads allen-p sent emails from data/allen-p_sent.json (~2,156 emails)
    - Builds FAISS knowledge base from computer science textbooks (~900+ chunks)
    - Initializes EvaluatorAgent and FallbackAgent
"""

import argparse
import sys
import time
from typing import Any

from agents.evaluator_agent import EvaluatorAgent
from agents.fallback_agent import FallbackAgent
from agents.planner_agent import PlannerAgent
from agents.rag_agent import RAGAgent
from agents.style_agent import ChatStyleAgent
from loaders.email_loader import load_sent_emails
from models import FallbackResponse


# ── Display constants ────────────────────────────────────────────────────────

_WIDE = "═" * 64
_THIN = "─" * 64


# ── Display helpers ──────────────────────────────────────────────────────────

def _print_header() -> None:
    print(f"\n{_WIDE}")
    print("  Digital Clone — Phillip Allen  (Enron VP, Western Energy)")
    print("  5-Agent LangGraph Pipeline · Style + RAG + Eval + Fallback")
    print(_WIDE)


def _print_result(query: str, query_type: str, state: dict[str, Any]) -> None:
    """Print a formatted pipeline result."""
    final = state.get("final_response")
    evaluation = state.get("evaluation")
    timing = state.get("timing", {})
    error = state.get("error")

    print(f"\n  [{query_type.upper()}]  {query}")
    print(_THIN)

    if isinstance(final, FallbackResponse):
        print(f"  Decision : FALLBACK  (reason: {final.trigger_reason})")
        print(f"  Summary  : {final.context_summary}")
        print(f"  Book at  : {final.calendar_link}")
        slots = ", ".join(final.available_slots[:2])
        print(f"  Slots    : {slots}")
    elif isinstance(final, str) and final:
        print(f"  Decision : DELIVER")
        # Word-wrap long responses at 60 chars
        words = final.split()
        line, lines = [], []
        for w in words:
            if sum(len(x) + 1 for x in line) + len(w) > 60:
                lines.append(" ".join(line))
                line = [w]
            else:
                line.append(w)
        if line:
            lines.append(" ".join(line))
        print(f"  Response : {lines[0]}")
        for extra in lines[1:]:
            print(f"             {extra}")
    elif error:
        print(f"  Decision : ERROR")
        print(f"  Error    : {error}")
    else:
        print(f"  Decision : (no response)")

    if evaluation:
        print(
            f"  Scores   : style={evaluation.style_score:.2f}  "
            f"ground={evaluation.groundedness_score:.2f}  "
            f"conf={evaluation.confidence_score:.2f}  "
            f"final={evaluation.final_score:.2f}"
        )

    ms = timing.get("total_ms", 0)
    if ms:
        print(f"  Latency  : {ms:.0f} ms")
    print()


# ── Pipeline bootstrap ───────────────────────────────────────────────────────

def build_pipeline(verbose: bool = True) -> PlannerAgent:
    """Initialize all agents and build the full pipeline.

    First-run note: the knowledge base download from HuggingFace may take
    1–3 minutes. Subsequent runs use the local cache and are fast.
    """
    if verbose:
        print(f"\nInitializing pipeline...\n")

    # Phase 1: Style learning from cached Enron emails
    t0 = time.perf_counter()
    if verbose:
        print("  [1/4] Loading Enron emails (allen-p)...", end=" ", flush=True)
    emails = load_sent_emails("allen-p")
    style_agent = ChatStyleAgent("allen-p")
    style_agent.build_profile(emails)
    if verbose:
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"{len(emails):,} emails · {elapsed:.0f} ms")

    # Phase 2: RAG knowledge base (downloads once, cached to data/)
    t0 = time.perf_counter()
    if verbose:
        print("  [2/4] Building knowledge base (CS textbooks)...", end=" ", flush=True)
    rag_agent = RAGAgent(field="computer science")
    n_chunks = rag_agent.build_index()
    if verbose:
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"{n_chunks:,} chunks · {elapsed:.0f} ms")

    # Phase 3: Evaluator (no data needed)
    if verbose:
        print("  [3/4] Evaluator agent...", end=" ", flush=True)
    evaluator_agent = EvaluatorAgent()
    if verbose:
        print("ready")

    # Phase 4: Fallback (no data needed)
    if verbose:
        print("  [4/4] Fallback agent...", end=" ", flush=True)
    fallback_agent = FallbackAgent(employee_name="allen-p")
    if verbose:
        print("ready")

    planner = PlannerAgent(style_agent, rag_agent, evaluator_agent, fallback_agent)

    if verbose:
        print(f"\nPipeline ready.\n")

    return planner


# ── Demo mode ────────────────────────────────────────────────────────────────

# 6 queries spanning different types — covers the 5+ requirement
_DEMO_QUERIES: list[tuple[str, str]] = [
    (
        "What is machine learning and how does it differ from traditional programming?",
        "factual",
    ),
    (
        "How does gradient descent minimize a loss function step by step?",
        "technical",
    ),
    (
        "What is the relationship between information entropy and model uncertainty?",
        "philosophical",
    ),
    (
        "Tell me more about the thing we were discussing.",
        "ambiguous",
    ),
    (
        "What do you think about my career path in data science?",
        "personal",
    ),
    (
        "Can you schedule a call so we can discuss this in more detail?",
        "booking",
    ),
]


def run_demo(planner: PlannerAgent) -> None:
    """Run all demo queries and print formatted results."""
    print(f"Running {len(_DEMO_QUERIES)} demo queries:\n")
    for query, query_type in _DEMO_QUERIES:
        state = planner.run(query, query_type=query_type)
        _print_result(query, query_type, state)


# ── Interactive REPL ─────────────────────────────────────────────────────────

def run_interactive(planner: PlannerAgent) -> None:
    """Interactive REPL: accept queries until 'quit' or Ctrl-C."""
    print('Enter a query (or "quit" / Ctrl-C to exit):\n')

    while True:
        try:
            raw = input("  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not raw:
            continue
        if raw.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        try:
            state = planner.run(raw, query_type="interactive")
            _print_result(raw, "interactive", state)
        except ValueError as exc:
            print(f"  [error] {exc}\n")


# ── Entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Digital Clone CLI — chat with Phillip Allen's AI clone",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  python cli.py --demo\n'
            '  python cli.py --query "What is machine learning?"\n'
            "  python cli.py  # interactive REPL"
        ),
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run 6 demo queries (factual, technical, personal, ambiguous, philosophical, booking)",
    )
    parser.add_argument(
        "--query",
        metavar="QUERY",
        help="Run a single query and exit",
    )
    args = parser.parse_args()

    _print_header()
    planner = build_pipeline(verbose=True)

    if args.demo:
        run_demo(planner)
    elif args.query:
        try:
            state = planner.run(args.query, query_type="cli")
            _print_result(args.query, "cli", state)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
    else:
        run_interactive(planner)


if __name__ == "__main__":
    main()
