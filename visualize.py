"""visualize.py — Generate all 6 required evaluation charts.

Reads outputs/style_profile.json and outputs/evaluation_results.json
(written by evaluate.py) and saves 6 PNG files to outputs/.

Required charts (R32–R37):
    R32  outputs/style_radar.png           — Style feature radar chart
    R33  outputs/style_distribution.png    — Style score distribution histogram
    R34  outputs/groundedness_distribution.png — Groundedness score distribution
    R35  outputs/final_score_breakdown.png — Final score breakdown with threshold
    R36  outputs/fallback_by_type.png      — Fallback rate by query type
    R37  outputs/latency_distribution.png  — End-to-end latency distribution

Usage:
    python visualize.py
    python visualize.py --results outputs/evaluation_results.json
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUTPUTS_DIR = Path("outputs")

# ── Color palette ─────────────────────────────────────────────────────────────
DELIVER_COLOR = "#2196F3"   # blue
FALLBACK_COLOR = "#FF5722"  # deep orange
STYLE_COLOR = "#9C27B0"     # purple
GROUND_COLOR = "#4CAF50"    # green
CONF_COLOR = "#FF9800"      # amber
THRESHOLD_COLOR = "#F44336" # red

QUERY_TYPE_COLORS = {
    "factual": "#2196F3",
    "technical": "#9C27B0",
    "personal": "#FF9800",
    "off_topic": "#607D8B",
    "booking": "#FF5722",
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data(results_path: Path, profile_path: Path) -> tuple[dict, dict]:
    """Load evaluation results and style profile JSON files."""
    with open(results_path) as f:
        results_data = json.load(f)
    with open(profile_path) as f:
        profile_data = json.load(f)
    return results_data, profile_data


# ── R32: Style feature radar chart ───────────────────────────────────────────

def plot_style_radar(profile_data: dict, out_path: Path) -> None:
    """Radar chart showing Allen's 11 style features (normalized embedding values)."""
    features = profile_data["style_features"]
    embedding = profile_data["style_embedding"]

    labels = [
        "Avg Sentence\nLength",
        "Vocabulary\nRichness",
        "Formality\nScore",
        "Punctuation\nDensity",
        "Capitalization\nRate",
        "Response\nLength",
        "Question\nFrequency",
        "Exclamation\nFrequency",
        "Greeting\nFrequency",
        "Closing\nFrequency",
        "Technical\nTerm Density",
    ]

    # Normalize raw features to [0, 1] using min-max within observed range.
    # We use the embedding values (already scaled by the embedder) for the shape,
    # but annotate with raw feature values for interpretability.
    values = list(embedding)

    N = len(values)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # close the polygon
    values_closed = values + values[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"})

    ax.plot(angles, values_closed, linewidth=2, linestyle="solid", color=DELIVER_COLOR)
    ax.fill(angles, values_closed, alpha=0.25, color=DELIVER_COLOR)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], size=7, color="grey")
    ax.grid(color="grey", linestyle="--", linewidth=0.5, alpha=0.7)

    # Annotate with raw feature values at each vertex
    raw_vals = list(features.values())
    fmt_map = {
        0: f"{raw_vals[0]:.1f} words",
        1: f"{raw_vals[1]:.3f}",
        2: f"{raw_vals[2]:.2f}",
        3: f"{raw_vals[3]:.2f}",
        4: f"{raw_vals[4]:.2f}",
        5: f"{raw_vals[5]:.0f} words",
        6: f"{raw_vals[6]:.2f}",
        7: f"{raw_vals[7]:.2f}",
        8: f"{raw_vals[8]:.2f}",
        9: f"{raw_vals[9]:.2f}",
        10: f"{raw_vals[10]:.3f}",
    }
    for i, (angle, val, fmt) in enumerate(zip(angles[:-1], values, fmt_map.values())):
        x = (val + 0.15) * np.cos(angle)
        y = (val + 0.15) * np.sin(angle)
        ax.annotate(
            fmt,
            xy=(angle, val + 0.12),
            ha="center",
            va="center",
            fontsize=7,
            color="#333333",
        )

    ax.set_title(
        f"Allen Parrish — Communication Style Fingerprint\n"
        f"(Normalized from {len(labels)} features extracted across 2,156 sent emails)",
        size=11,
        fontweight="bold",
        pad=20,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── R33: Style score distribution ─────────────────────────────────────────────

def plot_style_distribution(results: list[dict], out_path: Path) -> None:
    """Histogram of style scores, colored by deliver/fallback decision."""
    scored = [r for r in results if r.get("style_score") is not None]
    deliver_scores = [r["style_score"] for r in scored if r["decision"] == "deliver"]
    fallback_scores = [r["style_score"] for r in scored if r["decision"] == "fallback"]

    fig, ax = plt.subplots(figsize=(8, 5))

    bins = np.linspace(0, 1, 16)
    ax.hist(deliver_scores, bins=bins, color=DELIVER_COLOR, alpha=0.75, label="Deliver", edgecolor="white")
    ax.hist(fallback_scores, bins=bins, color=FALLBACK_COLOR, alpha=0.75, label="Fallback", edgecolor="white")

    if scored:
        all_style = [r["style_score"] for r in scored]
        mean_val = np.mean(all_style)
        ax.axvline(mean_val, color="#333333", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.3f}")

    ax.axvline(0.90, color="green", linestyle=":", linewidth=1.5, label="Target: 0.90")

    ax.set_xlabel("Style Score", fontsize=11)
    ax.set_ylabel("Query Count", fontsize=11)
    ax.set_title("Style Score Distribution\n(Cosine similarity: response embedding vs Allen's style profile)", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── R34: Groundedness score distribution ──────────────────────────────────────

def plot_groundedness_distribution(results: list[dict], out_path: Path) -> None:
    """Histogram of groundedness scores, colored by query type."""
    scored = [r for r in results if r.get("groundedness_score") is not None]

    fig, ax = plt.subplots(figsize=(8, 5))

    bins = np.linspace(0, 1, 16)
    for qtype, color in QUERY_TYPE_COLORS.items():
        scores = [r["groundedness_score"] for r in scored if r["query_type"] == qtype]
        if scores:
            ax.hist(scores, bins=bins, color=color, alpha=0.75, label=qtype.replace("_", " ").title(), edgecolor="white")

    if scored:
        all_g = [r["groundedness_score"] for r in scored]
        mean_val = np.mean(all_g)
        ax.axvline(mean_val, color="#333333", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.3f}")

    ax.axvline(0.60, color="green", linestyle=":", linewidth=1.5, label="Target: 0.60")

    ax.set_xlabel("Groundedness Score", fontsize=11)
    ax.set_ylabel("Query Count", fontsize=11)
    ax.set_title("Groundedness Score Distribution by Query Type\n(LLM-as-judge: factual accuracy relative to retrieved chunks)", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── R35: Final score breakdown with threshold ──────────────────────────────────

def plot_final_score_breakdown(results: list[dict], config: dict, out_path: Path) -> None:
    """Stacked bar chart: style/groundedness/confidence contributions, threshold line."""
    scored = [r for r in results if r.get("final_score") is not None]
    if not scored:
        print(f"  Skipped: {out_path} (no scored results)")
        return

    sw = config.get("style_weight", 0.4)
    gw = config.get("groundedness_weight", 0.4)
    cw = config.get("confidence_weight", 0.2)
    threshold = config.get("threshold", 0.75)

    # Short labels for x-axis
    labels = []
    for r in scored:
        q = r["query"][:28]
        qtype = r["query_type"]
        decision = r["decision"]
        labels.append(f"{q}…\n[{qtype}]")

    style_contrib = [r["style_score"] * sw for r in scored]
    ground_contrib = [r["groundedness_score"] * gw for r in scored]
    conf_contrib = [r["confidence_score"] * cw for r in scored]

    x = np.arange(len(scored))
    fig, ax = plt.subplots(figsize=(12, 6))

    bars_s = ax.bar(x, style_contrib, color=STYLE_COLOR, alpha=0.85, label=f"Style (×{sw})")
    bars_g = ax.bar(x, ground_contrib, bottom=style_contrib, color=GROUND_COLOR, alpha=0.85, label=f"Groundedness (×{gw})")
    bars_c = ax.bar(
        x,
        conf_contrib,
        bottom=[s + g for s, g in zip(style_contrib, ground_contrib)],
        color=CONF_COLOR,
        alpha=0.85,
        label=f"Confidence (×{cw})",
    )

    # Threshold line
    ax.axhline(threshold, color=THRESHOLD_COLOR, linestyle="--", linewidth=2, label=f"Threshold: {threshold}")

    # Mark fallback bars with an X
    for i, r in enumerate(scored):
        if r["decision"] == "fallback":
            ax.text(i, r["final_score"] + 0.02, "✗", ha="center", va="bottom", fontsize=12, color=FALLBACK_COLOR, fontweight="bold")
        else:
            ax.text(i, r["final_score"] + 0.02, "✓", ha="center", va="bottom", fontsize=10, color="black")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, rotation=15, ha="right")
    ax.set_ylabel("Score Contribution", fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_title(
        f"Final Score Breakdown by Query\n"
        f"(weights: style={sw}, groundedness={gw}, confidence={cw}  |  threshold={threshold})",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── R36: Fallback rate by query type ──────────────────────────────────────────

def plot_fallback_by_type(results: list[dict], out_path: Path) -> None:
    """Grouped bar chart: deliver vs fallback count per query type."""
    query_types = list(QUERY_TYPE_COLORS.keys())

    deliver_counts = []
    fallback_counts = []
    present_types = []

    for qtype in query_types:
        type_results = [r for r in results if r["query_type"] == qtype]
        if not type_results:
            continue
        present_types.append(qtype)
        deliver_counts.append(sum(1 for r in type_results if r["decision"] == "deliver"))
        fallback_counts.append(sum(1 for r in type_results if r["decision"] == "fallback"))

    x = np.arange(len(present_types))
    width = 0.35

    fig, (ax_main, ax_rate) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: stacked counts
    ax_main.bar(x, deliver_counts, width * 1.8, color=DELIVER_COLOR, alpha=0.85, label="Deliver")
    ax_main.bar(x, fallback_counts, width * 1.8, bottom=deliver_counts, color=FALLBACK_COLOR, alpha=0.85, label="Fallback")

    for i, (d, f) in enumerate(zip(deliver_counts, fallback_counts)):
        total = d + f
        ax_main.text(i, total + 0.05, str(total), ha="center", va="bottom", fontsize=10)

    ax_main.set_xticks(x)
    ax_main.set_xticklabels([t.replace("_", " ").title() for t in present_types], fontsize=10)
    ax_main.set_ylabel("Query Count", fontsize=11)
    ax_main.set_title("Query Counts by Type\n(Deliver vs Fallback)", fontsize=11, fontweight="bold")
    ax_main.legend(fontsize=9)
    ax_main.grid(axis="y", alpha=0.4)
    ax_main.set_ylim(0, max(d + f for d, f in zip(deliver_counts, fallback_counts)) + 1.5)

    # Right: fallback rate per type
    rates = [
        f / (d + f) * 100 if (d + f) > 0 else 0
        for d, f in zip(deliver_counts, fallback_counts)
    ]
    colors = [QUERY_TYPE_COLORS[t] for t in present_types]
    ax_rate.bar(x, rates, color=colors, alpha=0.85, edgecolor="white")
    ax_rate.axhline(30, color=THRESHOLD_COLOR, linestyle="--", linewidth=1.5, label="Target lower: 30%")
    ax_rate.axhline(40, color=THRESHOLD_COLOR, linestyle=":", linewidth=1.5, label="Target upper: 40%")
    ax_rate.fill_between([-0.5, len(present_types) - 0.5], 30, 40, color=THRESHOLD_COLOR, alpha=0.08, label="Target band")

    for i, (rate, (d, f)) in enumerate(zip(rates, zip(deliver_counts, fallback_counts))):
        ax_rate.text(i, rate + 1.5, f"{rate:.0f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax_rate.set_xticks(x)
    ax_rate.set_xticklabels([t.replace("_", " ").title() for t in present_types], fontsize=10)
    ax_rate.set_ylabel("Fallback Rate (%)", fontsize=11)
    ax_rate.set_ylim(0, 115)
    ax_rate.set_title("Fallback Rate by Query Type\n(Target: 30–40% overall)", fontsize=11, fontweight="bold")
    ax_rate.legend(fontsize=8, loc="upper left")
    ax_rate.grid(axis="y", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── R37: Latency distribution ─────────────────────────────────────────────────

def plot_latency_distribution(results: list[dict], summary: dict, out_path: Path) -> None:
    """Histogram of end-to-end latency with mean and p95 lines, broken out by phase."""
    latencies = [r["total_ms"] for r in results if r.get("total_ms") is not None]
    if not latencies:
        print(f"  Skipped: {out_path} (no latency data)")
        return

    mean_ms = summary.get("total_ms_mean", np.mean(latencies))
    p95_ms = summary.get("total_ms_p95", np.percentile(latencies, 95))
    p50_ms = summary.get("total_ms_p50", np.percentile(latencies, 50))

    fig, (ax_hist, ax_phase) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: histogram
    ax_hist.hist(latencies, bins=8, color=DELIVER_COLOR, alpha=0.8, edgecolor="white")
    ax_hist.axvline(mean_ms, color="#333333", linestyle="--", linewidth=2, label=f"Mean: {mean_ms:.0f}ms")
    ax_hist.axvline(p50_ms, color="#9C27B0", linestyle="-.", linewidth=1.5, label=f"p50: {p50_ms:.0f}ms")
    ax_hist.axvline(p95_ms, color=THRESHOLD_COLOR, linestyle=":", linewidth=2, label=f"p95: {p95_ms:.0f}ms")
    ax_hist.axvline(1000, color="green", linestyle="-", linewidth=1.5, alpha=0.6, label="Target: 1,000ms")

    ax_hist.set_xlabel("Latency (ms)", fontsize=11)
    ax_hist.set_ylabel("Query Count", fontsize=11)
    ax_hist.set_title("End-to-End Latency Distribution\n(All queries)", fontsize=11, fontweight="bold")
    ax_hist.legend(fontsize=9)
    ax_hist.grid(axis="y", alpha=0.4)

    # Right: per-phase breakdown (stacked bar per query)
    phase_keys = [
        ("style_ms", "Style Agent", STYLE_COLOR),
        ("rag_ms", "RAG Agent", GROUND_COLOR),
        ("evaluator_ms", "Evaluator", CONF_COLOR),
        ("deliver_ms", "Deliver/Fallback", DELIVER_COLOR),
        ("fallback_ms", "Fallback", FALLBACK_COLOR),
    ]

    # Collect phase data (merge deliver_ms and fallback_ms as the final step)
    phase_labels = []
    phase_data = {key: [] for key, _, _ in phase_keys[:4]}  # style, rag, evaluator, deliver/fallback

    for r in results:
        phase_labels.append(r["query"][:20] + "…")
        phase_data["style_ms"].append(r.get("style_ms") or 0)
        phase_data["rag_ms"].append(r.get("rag_ms") or 0)
        phase_data["evaluator_ms"].append(r.get("evaluator_ms") or 0)
        final_phase = (r.get("deliver_ms") or 0) + (r.get("fallback_ms") or 0)
        phase_data["deliver_ms"].append(final_phase)

    x = np.arange(len(phase_labels))
    bottom = np.zeros(len(phase_labels))

    for key, label, color in phase_keys[:4]:
        vals = np.array(phase_data[key])
        ax_phase.bar(x, vals, bottom=bottom, color=color, alpha=0.85, label=label, edgecolor="white")
        bottom += vals

    ax_phase.set_xticks(x)
    ax_phase.set_xticklabels(phase_labels, fontsize=6, rotation=35, ha="right")
    ax_phase.set_ylabel("Latency (ms)", fontsize=11)
    ax_phase.set_title("Latency Breakdown by Pipeline Phase\n(Stacked per query)", fontsize=11, fontweight="bold")
    ax_phase.legend(fontsize=8, loc="upper right")
    ax_phase.grid(axis="y", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate evaluation charts for the Digital Clone pipeline",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=OUTPUTS_DIR / "evaluation_results.json",
        help="Path to evaluation_results.json (default: outputs/evaluation_results.json)",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=OUTPUTS_DIR / "style_profile.json",
        help="Path to style_profile.json (default: outputs/style_profile.json)",
    )
    args = parser.parse_args()

    if not args.results.exists():
        raise FileNotFoundError(f"Results not found: {args.results}. Run evaluate.py first.")
    if not args.profile.exists():
        raise FileNotFoundError(f"Profile not found: {args.profile}. Run evaluate.py first.")

    print(f"\nGenerating visualizations from: {args.results}")
    results_data, profile_data = load_data(args.results, args.profile)

    results = results_data["results"]
    summary = results_data["summary"]
    config = results_data["config"]
    label = results_data.get("label", "unknown")

    print(f"Config: {label}  |  {len(results)} queries\n")

    OUTPUTS_DIR.mkdir(exist_ok=True)

    plot_style_radar(profile_data, OUTPUTS_DIR / "style_radar.png")
    plot_style_distribution(results, OUTPUTS_DIR / "style_distribution.png")
    plot_groundedness_distribution(results, OUTPUTS_DIR / "groundedness_distribution.png")
    plot_final_score_breakdown(results, config, OUTPUTS_DIR / "final_score_breakdown.png")
    plot_fallback_by_type(results, OUTPUTS_DIR / "fallback_by_type.png")
    plot_latency_distribution(results, summary, OUTPUTS_DIR / "latency_distribution.png")

    print(f"\nAll 6 charts written to {OUTPUTS_DIR}/")


if __name__ == "__main__":
    main()
