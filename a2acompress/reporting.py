"""Release artefacts: the report, the results file, and the charts.

Every table here carries the full-cost numbers.  Payload-only and transport
figures appear too, but they are always labelled as what they are, so no line
of this report can be quoted as an API-token saving unless it is one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import __version__
from .benchmark import Evaluation
from .dictionary import Dictionary
from .optimize import (
    PRACTICAL_BREAK_EVEN_HANDOFFS,
    PRACTICAL_SAVING_PERCENT,
    OptimizationRun,
)
from .protocol import reconstruction_instructions

DISCLAIMER = (
    "GPT and Claude APIs cannot consume learned custom token IDs. This project never "
    "invents tokens: the compact payload, the dictionary, and the reconstruction "
    "instructions are all ordinary text, counted with the actual `cl100k_base` encoder."
)


def write_release(run: OptimizationRun, output_dir: Path, charts: bool = True) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    results = run.to_json()
    results_path = output_dir / "optimization_results.json"
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    written.append(results_path)

    protocol_path = output_dir / "best_protocol.json"
    protocol_path.write_text(
        json.dumps(_protocol_payload(run), indent=2) + "\n", encoding="utf-8"
    )
    written.append(protocol_path)

    dictionary_path = output_dir / "best_dictionary.json"
    dictionary_path.write_text(
        json.dumps(_dictionary_payload(run.winner_dictionary), indent=2) + "\n", encoding="utf-8"
    )
    written.append(dictionary_path)

    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(run.manifest, indent=2) + "\n", encoding="utf-8")
    written.append(manifest_path)

    report_path = output_dir / "optimization_report.md"
    report_path.write_text(render_report(run), encoding="utf-8")
    written.append(report_path)

    readme_path = output_dir / "README.md"
    readme_path.write_text(render_release_readme(run), encoding="utf-8")
    written.append(readme_path)

    if charts:
        from .charts import write_charts

        written.extend(write_charts(results, output_dir / "charts"))
    return written


def rerender_charts(release_dir: Path) -> list[Path]:
    """Re-draw a published release's charts from its own results file."""
    from .charts import write_charts

    release_dir = Path(release_dir)
    results = json.loads((release_dir / "optimization_results.json").read_text(encoding="utf-8"))
    return write_charts(results, release_dir / "charts")


def _protocol_payload(run: OptimizationRun) -> dict[str, Any]:
    configuration = run.winner.configuration
    summary = run.winner.summary or {}
    return {
        "tool_version": __version__,
        "verdict": run.verdict,
        "strategy": configuration.strategy,
        "label": configuration.label,
        "protocol": configuration.options.to_json(),
        "dictionary_parameters": {
            "max_ngram": configuration.max_ngram,
            "min_frequency": configuration.min_frequency,
            "vocabulary_budget": configuration.vocabulary_budget,
            "selected_entries": run.winner.dictionary_size,
        },
        "reconstruction_instructions": reconstruction_instructions(
            configuration.options, run.winner_dictionary
        ),
        "holdout": {key: value for key, value in summary.items() if key != "per_session"},
        "manifest_fingerprint": run.manifest.get("corpus_fingerprint"),
        "seed": run.manifest.get("seed"),
    }


def _dictionary_payload(dictionary: Dictionary | None) -> dict[str, Any]:
    if dictionary is None or not len(dictionary):
        return {
            "size": 0,
            "note": "The selected configuration uses no learned dictionary; the compact "
                    "schema alone won on full held-out cost.",
            "entries": [],
        }
    return dictionary.to_json()


def render_report(run: OptimizationRun) -> str:
    winner = run.winner
    summary = winner.summary or {}
    manifest = run.manifest
    baseline = run.baseline
    lines: list[str] = []

    lines += [
        "# A2A protocol compression - optimization report",
        "",
        f"**Verdict: `{run.verdict}`**",
        "",
    ]
    for reason in run.verdict_reasons:
        lines.append(f"- {reason}")
    lines += [
        "",
        f"Thresholds: `practical` requires at least {PRACTICAL_SAVING_PERCENT:.0f}% full "
        f"held-out token saving *and* a median break-even within "
        f"{PRACTICAL_BREAK_EVEN_HANDOFFS} handoffs. A winner that misses either is still "
        "shipped, marked `research-only`.",
        "",
        "## What was measured",
        "",
        DISCLAIMER,
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Corpus | `{manifest['adapter']}` |",
        f"| Tasks | {manifest['corpus']['tasks']:,} ({manifest['train']['tasks']:,} train / "
        f"{manifest['holdout']['tasks']:,} held out, split by complete trajectory) |",
        f"| Handoffs | {manifest['corpus']['handoffs']:,} "
        f"({manifest['corpus']['handoffs_per_task']} per task) |",
        f"| Encoder | actual `{manifest['encoding']}` |",
        f"| Seed | {manifest['seed']} |",
        f"| Corpus fingerprint | `{manifest['corpus_fingerprint'][:16]}` |",
        f"| Handoff kinds | {', '.join(f'{k} {v:,}' for k, v in manifest['corpus']['kinds'].items())} |",
        "",
        "## Selected configuration",
        "",
        f"`{winner.configuration.label}` - selected from "
        f"{sum(len(cycle.evaluations) for cycle in run.cycles):,} evaluated configurations "
        f"across {len(run.cycles)} cycle(s).",
        "",
        _dictionary_note(run),
        "",
        "| Held-out metric | Tokens |",
        "|---|---:|",
        f"| Raw canonical JSON (baseline) | {summary.get('raw_tokens', 0):,} |",
        f"| Compact payload | {summary.get('payload_tokens', 0):,} |",
        f"| Dictionary bootstrap | {summary.get('bootstrap_tokens', 0):,} |",
        f"| Dictionary updates | {summary.get('update_tokens', 0):,} |",
        f"| Reconstruction instructions | {summary.get('instruction_tokens', 0):,} |",
        f"| **Full cost (what is compared)** | **{summary.get('full_tokens', 0):,}** |",
        "",
        "| Held-out result | Value |",
        "|---|---:|",
        f"| Full-cost saving | {summary.get('full_saving_percent', 0.0):.2f}% |",
        f"| Payload-only saving (not a claim) | {summary.get('payload_only_saving_percent', 0.0):.2f}% |",
        f"| Median break-even | {_break_even(summary.get('median_break_even_handoffs'))} |",
        f"| Sessions breaking even within 10 handoffs | "
        f"{summary.get('break_even_within_10_percent', 0.0):.1f}% |",
        f"| Sessions never breaking even | {summary.get('sessions_never_breaking_even', 0):,} |",
        f"| Round-trip losslessness | "
        f"{'exact on every held-out record' if winner.verification.get('lossless') else 'FAILED'} |",
        "",
        "### Overhead paid once instead of per session",
        "",
        "If the reconstruction instructions and the dictionary are cached and shared across "
        "the whole held-out set rather than re-sent per session, the same payloads cost "
        f"{summary.get('shared_full_tokens', 0):,} tokens, a "
        f"{summary.get('shared_full_saving_percent', 0.0):.2f}% saving. This is the optimistic "
        "bound; the verdict above uses the per-session figure.",
        "",
        "### Transport size (separate from tokens)",
        "",
        f"gzip: {summary.get('raw_gzip_bytes', 0):,} bytes raw vs "
        f"{summary.get('payload_gzip_bytes', 0):,} bytes compact "
        f"({summary.get('transport_saving_percent', 0.0):.1f}% smaller). "
        "Transport compression does not reduce API token cost and is never counted as such.",
        "",
    ]

    lines += ["## The loop", "", f"Stopped because: {run.stop_reason}.", ""]
    lines += [
        "| Cycle | Change | Winner | Full-cost saving | vs best so far |",
        "|---|---|---|---:|---:|",
    ]
    for cycle in run.cycles:
        cycle_summary = cycle.winner.summary if cycle.winner else {}
        change = cycle.enabled_flag or "protocol v1"
        lines.append(
            f"| {cycle.index} | `{change}` | `{cycle.winner.configuration.label if cycle.winner else '-'}` | "
            f"{(cycle_summary or {}).get('full_saving_percent', 0.0):.2f}% | "
            f"{cycle.improvement_percent:+.2f}% |"
        )
    lines.append("")
    for cycle in run.cycles:
        if cycle.index:
            lines.append(f"- **cycle {cycle.index}** enabled `{cycle.enabled_flag}`: {cycle.reason}")
    lines.append("")

    if baseline is not None and baseline.summary:
        lines += [
            "## v1 versus the selected protocol",
            "",
            "| | v1 baseline | selected |",
            "|---|---:|---:|",
            f"| Configuration | `{baseline.configuration.label}` | `{winner.configuration.label}` |",
            f"| Full held-out cost | {baseline.summary['full_tokens']:,} | {summary.get('full_tokens', 0):,} |",
            f"| Full-cost saving | {baseline.summary['full_saving_percent']:.2f}% | "
            f"{summary.get('full_saving_percent', 0.0):.2f}% |",
            "",
        ]

    lines += ["## Stability across splits", "", _stability(run), ""]
    lines += ["## Top configurations by full held-out cost", "", _leaderboard(run), ""]
    lines += [
        "## Rejected strategies",
        "",
        _rejections(run),
        "",
        "## Reproducing this run",
        "",
        "```bash",
        f"a2acompress optimize --adapter {manifest['adapter']}"
        + (f" --source {manifest['source']}" if manifest.get("source") else "")
        + (f" --limit {manifest['task_limit']}" if manifest.get("task_limit") else "")
        + f" --seed {manifest['seed']} --output release",
        "```",
        "",
        f"The corpus fingerprint `{manifest['corpus_fingerprint'][:16]}` in `run_manifest.json` "
        "identifies the exact canonical records used; the seed fixes the train/held-out split.",
        "",
    ]
    return "\n".join(lines)


def _dictionary_note(run: OptimizationRun) -> str:
    """State plainly how much learned vocabulary actually survived."""
    configuration = run.winner.configuration
    if configuration.strategy != "learned_dictionary":
        return (
            "The winner uses **no learned dictionary**: on this corpus the compact schema alone "
            "was cheaper once the dictionary's bootstrap had to travel with every session."
        )
    budget = configuration.vocabulary_budget
    selected = run.winner.dictionary_size
    used = run.winner.dictionary_used
    line = (
        f"The winner's dictionary budget was {budget:,} entries, but only **{selected:,}** "
        f"survived, and {used:,} of those were used on held-out data."
    )
    if configuration.options.prune_unprofitable and selected < budget:
        line += (
            " The rest were dropped by pruning: an entry that has to be shipped with the session "
            "only pays for itself if it is reused enough to cover its own bootstrap line. "
            "Most of the saving therefore comes from the compact schema, not from the vocabulary."
        )
    return line


def _break_even(value: Any) -> str:
    if value is None:
        return "not reached inside a session"
    return f"{float(value):.1f} handoffs"


def _stability(run: OptimizationRun) -> str:
    """The selected configuration re-tested on different train/held-out splits."""
    stability = run.stability or {}
    runs = stability.get("runs") or []
    if not runs:
        return "Stability across splits was not measured for this run."

    summary = run.winner.summary or {}
    lines = [
        "The selected configuration was re-run end to end on other seeded splits of the same "
        "corpus. A result that only holds on one split is an artefact of that split.",
        "",
        "| Split seed | Full-cost saving | Median break-even | Dictionary | Lossless |",
        "|---:|---:|---:|---:|---|",
        f"| {run.manifest.get('seed')} (selected) | "
        f"{summary.get('full_saving_percent', 0.0):.2f}% | "
        f"{_break_even(summary.get('median_break_even_handoffs'))} | "
        f"{run.winner.dictionary_size:,} | "
        f"{'yes' if run.winner.verification.get('lossless') else 'NO'} |",
    ]
    for row in runs:
        saving = row.get("full_saving_percent")
        lines.append(
            f"| {row['seed']} | "
            + (f"{saving:.2f}%" if saving is not None else "rejected")
            + f" | {_break_even(row.get('median_break_even_handoffs'))} | "
            f"{row.get('dictionary_size', 0):,} | {'yes' if row.get('lossless') else 'NO'} |"
        )

    spread = stability.get("spread_percentage_points")
    if spread is not None:
        lines += [
            "",
            f"Spread across the re-tested splits: {spread:.2f} percentage points "
            f"({stability.get('min_full_saving_percent', 0.0):.2f}% to "
            f"{stability.get('max_full_saving_percent', 0.0):.2f}%). "
            + (
                "Every re-test round-tripped exactly."
                if stability.get("all_lossless")
                else "**A re-test failed verification; treat the headline number with suspicion.**"
            ),
        ]

    overlap = run.dictionary_overlap or {}
    if overlap.get("entries"):
        if overlap.get("measured"):
            lines += [
                "",
                f"Duplicate spans in the selected dictionary: {overlap['entries']:,} entries, "
                f"{overlap['distinct_texts']:,} distinct, "
                f"{overlap['contained_in_another']:,} of which are substrings of another entry. "
                "Longest-match substitution resolves the overlap at encode time, but overlapping "
                "entries still each pay their own bootstrap line.",
            ]
        else:
            lines += [
                "",
                f"Duplicate-span analysis skipped: {overlap['entries']:,} entries is above the "
                "measurement limit.",
            ]
    return "\n".join(lines)


def _leaderboard(run: OptimizationRun, limit: int = 10) -> str:
    rows: list[tuple[int, Evaluation]] = []
    for cycle in run.cycles:
        for evaluation in cycle.evaluations:
            if evaluation.accepted and evaluation.summary:
                rows.append((evaluation.full_tokens, evaluation))
    rows.sort(key=lambda row: row[0])
    seen: set[str] = set()
    lines = [
        "| Rank | Cycle | Configuration | Dictionary | Full cost | Full saving | Break-even |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    rank = 0
    for _cost, evaluation in rows:
        key = f"{evaluation.cycle}:{evaluation.configuration.label}"
        if key in seen:
            continue
        seen.add(key)
        rank += 1
        summary = evaluation.summary or {}
        lines.append(
            f"| {rank} | {evaluation.cycle} | `{evaluation.configuration.label}` | "
            f"{evaluation.dictionary_size:,} | {summary['full_tokens']:,} | "
            f"{summary['full_saving_percent']:.2f}% | "
            f"{_break_even(summary.get('median_break_even_handoffs'))} |"
        )
        if rank >= limit:
            break
    return "\n".join(lines)


def _rejections(run: OptimizationRun) -> str:
    reasons: dict[str, int] = {}
    for cycle in run.cycles:
        for evaluation in cycle.evaluations:
            if not evaluation.accepted:
                reasons[evaluation.reason] = reasons.get(evaluation.reason, 0) + 1
    if not reasons:
        return "Every evaluated configuration round-tripped exactly and was accepted."
    lines = ["| Reason | Configurations rejected |", "|---|---:|"]
    for reason, count in sorted(reasons.items(), key=lambda row: -row[1]):
        lines.append(f"| `{reason}` | {count:,} |")
    return "\n".join(lines)


def render_release_readme(run: OptimizationRun) -> str:
    manifest = run.manifest
    summary = run.winner.summary or {}
    source = manifest.get("source")
    command = (
        f"a2acompress optimize --adapter {manifest['adapter']}"
        + (f" --source {source}" if source else "")
        + (f" --limit {manifest['task_limit']}" if manifest.get("task_limit") else "")
        + f" --seed {manifest['seed']} --output release"
    )
    return "\n".join(
        [
            "# A2A compression release",
            "",
            f"**Verdict: `{run.verdict}`** - "
            f"{summary.get('full_saving_percent', 0.0):.2f}% full held-out token saving, "
            f"median break-even {_break_even(summary.get('median_break_even_handoffs'))}.",
            "",
            "## One-command quick start",
            "",
            "```bash",
            "pip install -e .",
            command,
            "```",
            "",
            "## What is in this folder",
            "",
            "| File | Contents |",
            "|---|---|",
            "| `optimization_report.md` | the readable result, including the verdict |",
            "| `optimization_results.json` | every cycle, every configuration, every held-out number |",
            "| `best_protocol.json` | the selected protocol flags and its reconstruction instructions |",
            "| `best_dictionary.json` | the selected dictionary (empty when the schema alone won) |",
            "| `run_manifest.json` | seed, corpus fingerprint, split, and search space |",
            "| `charts/` | full-cost and break-even charts |",
            "",
            "## Reading the numbers",
            "",
            DISCLAIMER,
            "",
            "The headline number is *full cost*: compact payload + dictionary bootstrap + "
            "dictionary updates + reconstruction instructions, compared against the raw "
            "canonical JSON of the same held-out handoffs. Payload-only and gzip transport "
            "figures are reported separately and are not token savings.",
            "",
        ]
    )
