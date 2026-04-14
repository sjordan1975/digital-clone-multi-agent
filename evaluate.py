"""evaluate.py — Run the full pipeline against a diverse query set.

Exercises all 5 agents end-to-end with 12 queries spanning factual CS,
personal opinion, off-topic, and booking types. Writes per-query scores,
decisions, and latency to outputs/ for use by visualize.py and iteration_log.md.

Usage:
    python evaluate.py                               # baseline config
    python evaluate.py --threshold 0.70              # tune threshold
    python evaluate.py --sw 0.5 --gw 0.3 --cw 0.2   # tune weights
    python evaluate.py --label "iteration-2"         # tag output file

Output files (always written to outputs/):
    style_profile.json       — StyleProfile with all 11 features (for radar chart)
    evaluation_results.json  — per-query scores, decisions, timing, summary
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from agents.evaluator_agent import EvaluatorAgent
from agents.fallback_agent import FallbackAgent
from agents.planner_agent import PlannerAgent
from agents.rag_agent import RAGAgent
from agents.style_agent import ChatStyleAgent
from loaders.email_loader import load_sent_emails
from models import FallbackResponse, StyleProfile

OUTPUTS_DIR = Path("outputs")

# ── 12-query diverse test set ─────────────────────────────────────────────────
#
# Design rationale:
#   - 7 factual CS queries: grounded in the computer science textbook corpus.
#     These should score high and deliver at baseline threshold 0.75.
#   - 3 personal/off-topic: the textbook has nothing on energy careers or
#     leadership. Groundedness score bottoms out → final score < 0.75 → fallback.
#   - 2 booking: user_request trigger fires regardless of evaluation score.
#
# Expected baseline fallback rate: ~5/12 = 42%. Tune threshold down to hit 30-40%.

QUERIES: list[tuple[str, str]] = [
    # ── Factual CS — expect DELIVER ──────────────────────────────────────────
    ("What is machine learning?", "factual"),
    ("How does gradient descent minimize a loss function?", "technical"),
    ("Explain the backpropagation algorithm step by step.", "technical"),
    ("What is a neural network and how does it learn from data?", "factual"),
    ("What is overfitting and how can it be prevented?", "factual"),
    ("How does regularization help prevent overfitting in machine learning?", "technical"),
    ("What is the difference between supervised and unsupervised learning?", "factual"),
    # ── Personal / off-topic — expect FALLBACK (low groundedness) ────────────
    ("What are your thoughts on career choices in the energy sector?", "personal"),
    ("Tell me about the history of energy trading markets.", "off_topic"),
    ("What makes a great leader in a corporate environment?", "personal"),
    # ── Booking — always FALLBACK (user_request trigger) ─────────────────────
    ("Can we schedule a call to discuss this in more detail?", "booking"),
    ("Let's set up a meeting to go over the project together.", "booking"),
]


# ── Pipeline bootstrap ────────────────────────────────────────────────────────

def build_pipeline(
    threshold: float,
    sw: float,
    gw: float,
    cw: float,
) -> tuple[PlannerAgent, StyleProfile]:
    """Build the full pipeline and return (planner, style_profile).

    style_profile is returned separately so evaluate() can save it to JSON
    for the radar chart visualization.
    """
    print("\nBuilding pipeline...")

    print("  [1/4] Loading emails (allen-p)...", end=" ", flush=True)
    emails = load_sent_emails("allen-p")
    style_agent = ChatStyleAgent("allen-p")
    style_agent.build_profile(emails)
    print(f"{len(emails):,} emails")

    print("  [2/4] Building knowledge base (computer science)...", end=" ", flush=True)
    rag_agent = RAGAgent(field="computer_science")
    n_chunks = rag_agent.build_index()
    print(f"{n_chunks:,} chunks")

    print("  [3/4] Evaluator...", end=" ", flush=True)
    evaluator_agent = EvaluatorAgent(
        threshold=threshold,
        style_weight=sw,
        groundedness_weight=gw,
        confidence_weight=cw,
    )
    print("ready")

    print("  [4/4] Fallback...", end=" ", flush=True)
    fallback_agent = FallbackAgent(employee_name="allen-p", threshold=threshold)
    print("ready\n")

    planner = PlannerAgent(style_agent, rag_agent, evaluator_agent, fallback_agent)
    return planner, style_agent._profile


# ── Query runner ──────────────────────────────────────────────────────────────

def run_queries(planner: PlannerAgent) -> list[dict]:
    """Run all QUERIES through the pipeline and return a list of result dicts."""
    results = []

    for i, (query, query_type) in enumerate(QUERIES, 1):
        prefix = f"  [{i:2d}/{len(QUERIES)}] {query_type:10s}  {query[:52]:<52}"
        print(prefix, end=" ", flush=True)

        state = planner.run(query, query_type=query_type)
        final = state.get("final_response")
        evaluation = state.get("evaluation")
        timing = state.get("timing", {})

        decision = "fallback" if isinstance(final, FallbackResponse) else "deliver"
        trigger = final.trigger_reason if isinstance(final, FallbackResponse) else None

        row = {
            "query": query,
            "query_type": query_type,
            "decision": decision,
            "trigger_reason": trigger,
            "raw_response": state.get("raw_response"),
            "styled_response": state.get("styled_response"),
            "style_score": evaluation.style_score if evaluation else None,
            "groundedness_score": evaluation.groundedness_score if evaluation else None,
            "confidence_score": evaluation.confidence_score if evaluation else None,
            "final_score": evaluation.final_score if evaluation else None,
            "total_ms": timing.get("total_ms"),
            "style_ms": timing.get("style_ms"),
            "rag_ms": timing.get("rag_ms"),
            "evaluator_ms": timing.get("evaluator_ms"),
            "deliver_ms": timing.get("deliver_ms"),
            "fallback_ms": timing.get("fallback_ms"),
        }
        results.append(row)

        if evaluation:
            print(
                f"→ {decision:7s}  "
                f"s={evaluation.style_score:.2f}  "
                f"g={evaluation.groundedness_score:.2f}  "
                f"c={evaluation.confidence_score:.2f}  "
                f"final={evaluation.final_score:.2f}  "
                f"{timing.get('total_ms', 0):.0f}ms"
            )
        else:
            print(f"→ {decision:7s}  (evaluation unavailable)")

    return results


# ── Summary computation ───────────────────────────────────────────────────────

def compute_summary(results: list[dict]) -> dict:
    """Aggregate scores and latency across all query results."""
    scored = [r for r in results if r["final_score"] is not None]
    n_fallback = sum(1 for r in results if r["decision"] == "fallback")
    latencies = [r["total_ms"] for r in results if r["total_ms"] is not None]

    def _stats(key: str) -> tuple[float, float]:
        vals = [r[key] for r in scored if r[key] is not None]
        if not vals:
            return 0.0, 0.0
        return float(np.mean(vals)), float(np.std(vals))

    style_mean, style_std = _stats("style_score")
    ground_mean, ground_std = _stats("groundedness_score")
    conf_mean, conf_std = _stats("confidence_score")
    final_mean, final_std = _stats("final_score")

    return {
        "n_total": len(results),
        "n_deliver": len(results) - n_fallback,
        "n_fallback": n_fallback,
        "fallback_rate": n_fallback / len(results) if results else 0.0,
        "style_score_mean": style_mean,
        "style_score_std": style_std,
        "groundedness_score_mean": ground_mean,
        "groundedness_score_std": ground_std,
        "confidence_score_mean": conf_mean,
        "confidence_score_std": conf_std,
        "final_score_mean": final_mean,
        "final_score_std": final_std,
        "total_ms_mean": float(np.mean(latencies)) if latencies else 0.0,
        "total_ms_p50": float(np.percentile(latencies, 50)) if latencies else 0.0,
        "total_ms_p95": float(np.percentile(latencies, 95)) if latencies else 0.0,
    }


# ── Output formatting ─────────────────────────────────────────────────────────

def print_summary(summary: dict, config: dict) -> None:
    """Print a human-readable summary table."""
    fb_rate = summary["fallback_rate"] * 100
    fb_ok = "✓" if 30 <= fb_rate <= 40 else "✗"
    style_ok = "✓" if summary["style_score_mean"] >= 0.90 else "✗"
    ground_ok = "✓" if summary["groundedness_score_mean"] >= 0.60 else "✗"

    print("\n" + "═" * 68)
    print("  Evaluation Summary")
    print("═" * 68)
    print(
        f"  Config      : threshold={config['threshold']}  "
        f"weights={config['style_weight']}/{config['groundedness_weight']}/{config['confidence_weight']}"
    )
    print(
        f"  Queries     : {summary['n_total']}  "
        f"({summary['n_deliver']} deliver, {summary['n_fallback']} fallback)"
    )
    print(f"  Fallback %  : {fb_rate:.1f}%  {fb_ok} (target: 30–40%)")
    print("─" * 68)
    print(
        f"  Style       : {summary['style_score_mean']:.3f} ± {summary['style_score_std']:.3f}"
        f"  {style_ok} (target: >0.90)"
    )
    print(
        f"  Groundedness: {summary['groundedness_score_mean']:.3f} ± {summary['groundedness_score_std']:.3f}"
        f"  {ground_ok} (target: >0.60)"
    )
    print(
        f"  Confidence  : {summary['confidence_score_mean']:.3f} ± {summary['confidence_score_std']:.3f}"
    )
    print(
        f"  Final score : {summary['final_score_mean']:.3f} ± {summary['final_score_std']:.3f}"
    )
    print("─" * 68)
    print(
        f"  Latency     : mean={summary['total_ms_mean']:.0f}ms  "
        f"p50={summary['total_ms_p50']:.0f}ms  "
        f"p95={summary['total_ms_p95']:.0f}ms"
    )
    print("═" * 68 + "\n")


def save_outputs(
    results: list[dict],
    summary: dict,
    config: dict,
    profile: StyleProfile,
    label: str,
) -> None:
    """Write evaluation_results.json and style_profile.json to outputs/."""
    OUTPUTS_DIR.mkdir(exist_ok=True)

    # style_profile.json — for radar chart (R32)
    profile_path = OUTPUTS_DIR / "style_profile.json"
    profile_data = {
        "employee_name": profile.employee_name,
        "style_features": profile.style_features,
        "style_embedding": profile.style_embedding,
        "last_updated": profile.last_updated.isoformat(),
    }
    profile_path.write_text(json.dumps(profile_data, indent=2))
    print(f"  Saved: {profile_path}")

    # evaluation_results.json — all per-query data + summary (R33–R37)
    results_path = OUTPUTS_DIR / "evaluation_results.json"
    output = {
        "label": label,
        "config": config,
        "results": results,
        "summary": summary,
    }
    results_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"  Saved: {results_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the Digital Clone pipeline across 12 diverse queries",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python evaluate.py                               # baseline\n"
            "  python evaluate.py --threshold 0.70             # lower threshold\n"
            "  python evaluate.py --sw 0.5 --gw 0.3 --cw 0.2  # tune weights\n"
            '  python evaluate.py --label "iteration-2"        # tag output'
        ),
    )
    parser.add_argument(
        "--threshold", type=float, default=0.75,
        help="Fallback threshold (default: 0.75)",
    )
    parser.add_argument("--sw", type=float, default=0.4, help="Style weight (default: 0.4)")
    parser.add_argument("--gw", type=float, default=0.4, help="Groundedness weight (default: 0.4)")
    parser.add_argument("--cw", type=float, default=0.2, help="Confidence weight (default: 0.2)")
    parser.add_argument(
        "--label", type=str, default="baseline",
        help="Label for this run (used in output JSON and iteration log)",
    )
    args = parser.parse_args()

    total = args.sw + args.gw + args.cw
    if abs(total - 1.0) > 1e-6:
        parser.error(f"Weights must sum to 1.0, got {total:.4f}")

    config = {
        "label": args.label,
        "threshold": args.threshold,
        "style_weight": args.sw,
        "groundedness_weight": args.gw,
        "confidence_weight": args.cw,
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
    }

    print(f"\nDigital Clone Evaluation — {args.label}")
    print(f"Config: threshold={args.threshold}  weights={args.sw}/{args.gw}/{args.cw}")

    planner, profile = build_pipeline(args.threshold, args.sw, args.gw, args.cw)

    print(f"Running {len(QUERIES)} queries:\n")
    results = run_queries(planner)

    summary = compute_summary(results)
    print_summary(summary, config)

    print("Saving outputs...")
    save_outputs(results, summary, config, profile, args.label)


if __name__ == "__main__":
    main()
