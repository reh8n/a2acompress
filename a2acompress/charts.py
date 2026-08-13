"""Charts for the release folder.

They render from `optimization_results.json` rather than from a live run
object, so a published release can be re-rendered without re-running the
optimizer.  Matplotlib uses the Agg backend so this works head-less in CI.

Charts show the full-cost accounting, never payload-only numbers, so a chart
lifted out of the report cannot overstate the result.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)

INK = "#1f2430"
ACCENT = "#2f6f4f"
WARN = "#a4462c"
MUTED = "#8a8f98"

MASK = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}


def write_charts(results: dict[str, Any], output_dir: Path) -> list[Path]:
    """Render every chart from a run's results payload."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        _cost_breakdown(results, output_dir / "full_cost_breakdown.png"),
        _budget_curve(results, output_dir / "full_cost_by_vocabulary_budget.png"),
        _cycle_progress(results, output_dir / "cycle_progress.png"),
        _break_even(results, output_dir / "break_even_distribution.png"),
    ]


def _finish(figure, axes, path: Path) -> Path:
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=144)
    plt.close(figure)
    return path


def _holdout(results: dict[str, Any]) -> dict[str, Any]:
    return results.get("winner_holdout") or {}


def _threshold(results: dict[str, Any], name: str, fallback: float) -> float:
    return float((results.get("thresholds") or {}).get(name, fallback))


def _cost_breakdown(results: dict[str, Any], path: Path) -> Path:
    summary = _holdout(results)
    figure, axes = plt.subplots(figsize=(7.5, 3.6))
    raw = summary.get("raw_tokens", 0)
    parts = [
        ("compact payload", summary.get("payload_tokens", 0), ACCENT),
        ("dictionary bootstrap", summary.get("bootstrap_tokens", 0), "#6d8bb0"),
        ("reconstruction instructions", summary.get("instruction_tokens", 0), MUTED),
    ]
    axes.barh(["raw canonical JSON"], [raw], color=INK, height=0.5)
    left = 0
    for label, value, colour in parts:
        axes.barh(["compact, full cost"], [value], left=left, color=colour, height=0.5, label=label)
        left += value
    axes.set_xlabel("actual cl100k_base tokens on the held-out split")
    axes.set_title(
        f"Full held-out cost: {left:,} vs {raw:,} tokens "
        f"({summary.get('full_saving_percent', 0.0):.1f}% saved)",
        loc="left",
    )
    axes.legend(frameon=False, fontsize=8, loc="lower right")
    return _finish(figure, axes, path)


def _winning_cycle(results: dict[str, Any]) -> dict[str, Any]:
    cycles = results.get("cycles") or []
    target = _holdout(results).get("full_tokens")
    for cycle in cycles:
        winner = cycle.get("winner") or {}
        if (winner.get("holdout") or {}).get("full_tokens") == target:
            return cycle
    return cycles[-1] if cycles else {}


def _budget_curve(results: dict[str, Any], path: Path) -> Path:
    cycle = _winning_cycle(results)
    by_budget: dict[int, int] = {}
    for evaluation in cycle.get("evaluations", []):
        if not evaluation.get("accepted"):
            continue
        budget = evaluation["configuration"]["vocabulary_budget"]
        cost = evaluation["holdout"]["full_tokens"]
        if budget not in by_budget or cost < by_budget[budget]:
            by_budget[budget] = cost

    figure, axes = plt.subplots(figsize=(7.5, 4))
    if by_budget:
        budgets = sorted(by_budget)
        costs = [by_budget[budget] for budget in budgets]
        labels = ["0 (schema only)" if budget == 0 else f"{budget:,}" for budget in budgets]
        axes.plot(labels, costs, marker="o", color=ACCENT)
        raw = _holdout(results).get("raw_tokens", 0)
        if raw:
            axes.axhline(raw, color=INK, linestyle="--", linewidth=1)
            axes.text(0, raw, " raw baseline", va="bottom", fontsize=8, color=INK, bbox=MASK)
    axes.set_xlabel("learned dictionary budget (entries)")
    axes.set_ylabel("full held-out cost (tokens)")
    axes.set_title(
        f"Best full cost per dictionary budget, cycle {cycle.get('cycle', 0)}", loc="left"
    )
    return _finish(figure, axes, path)


def _cycle_progress(results: dict[str, Any], path: Path) -> Path:
    cycles = results.get("cycles") or []
    figure, axes = plt.subplots(figsize=(7.5, 4))
    labels = [f"{cycle['cycle']}\n{cycle.get('enabled_flag') or 'v1'}" for cycle in cycles]
    savings = [
        ((cycle.get("winner") or {}).get("holdout") or {}).get("full_saving_percent", 0.0)
        for cycle in cycles
    ]
    colours = [ACCENT if value >= 0 else WARN for value in savings]
    axes.bar(labels, savings, color=colours, width=0.55)
    for index, value in enumerate(savings):
        axes.text(index, value, f"{value:.1f}%", ha="center", va="bottom", fontsize=8)

    threshold = _threshold(results, "practical_saving_percent", 15.0)
    axes.axhline(threshold, color=WARN, linestyle="--", linewidth=1)
    # The label sits below the line with a mask so it never collides with a bar
    # top or with the dashed line itself.
    axes.text(
        len(labels) - 0.45,
        threshold * 0.965,
        f"practical threshold ({threshold:.0f}%)",
        ha="right",
        va="top",
        fontsize=8,
        color=WARN,
        bbox=MASK,
    )
    axes.set_ylabel("full-cost saving on held-out data (%)")
    axes.set_title("Improvement cycles", loc="left")
    return _finish(figure, axes, path)


def _break_even(results: dict[str, Any], path: Path) -> Path:
    summary = _holdout(results)
    values = [row.get("break_even_handoffs") for row in summary.get("per_session", [])]
    reached = [value for value in values if value is not None]
    never = len(values) - len(reached)
    threshold = _threshold(results, "practical_break_even_handoffs", 10)

    figure, axes = plt.subplots(figsize=(7.5, 4))
    if reached:
        top = max(reached)
        axes.hist(reached, bins=range(1, min(top, 40) + 2), color=ACCENT, edgecolor="white")
    axes.axvline(threshold, color=WARN, linestyle="--", linewidth=1)
    axes.text(
        threshold,
        axes.get_ylim()[1] * 0.95,
        f" {threshold:.0f}-handoff threshold",
        fontsize=8,
        color=WARN,
        bbox=MASK,
    )
    axes.set_xlabel("handoffs until the compact stream is cheaper than raw")
    axes.set_ylabel("held-out sessions")
    axes.set_title(
        f"Break-even distribution ({never} of {len(values)} sessions never break even)",
        loc="left",
    )
    return _finish(figure, axes, path)
