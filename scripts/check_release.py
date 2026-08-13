#!/usr/bin/env python3
"""Validate a generated release folder.

CI runs this so a run that silently produced an incoherent report fails the
build.  It checks that every expected file exists, that the verdict is one of
the two allowed values, that the full-cost arithmetic in the report adds up,
and that the winner really is the cheapest accepted configuration.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REQUIRED_FILES = (
    "README.md",
    "optimization_report.md",
    "optimization_results.json",
    "best_protocol.json",
    "best_dictionary.json",
    "run_manifest.json",
)

REQUIRED_CHART_SUFFIX = ".png"


def fail(message: str) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: check_release.py <release-dir>", file=sys.stderr)
        return 2
    root = Path(argv[1])
    if not root.is_dir():
        fail(f"{root} is not a directory")

    for name in REQUIRED_FILES:
        path = root / name
        if not path.is_file() or path.stat().st_size == 0:
            fail(f"missing or empty: {path}")

    charts = sorted((root / "charts").glob(f"*{REQUIRED_CHART_SUFFIX}"))
    if not charts:
        fail("no charts were written")

    results = json.loads((root / "optimization_results.json").read_text(encoding="utf-8"))

    verdict = results.get("verdict")
    if verdict not in {"practical", "research-only"}:
        fail(f"verdict must be practical or research-only, got {verdict!r}")
    if not results.get("verdict_reasons"):
        fail("verdict has no stated reasons")
    if not results.get("stop_reason"):
        fail("the loop did not record why it stopped")

    winner = results.get("winner")
    if not winner or not winner.get("accepted"):
        fail("no accepted winner was selected")
    if not winner["verification"].get("lossless"):
        fail("the selected winner is not lossless")

    holdout = results.get("winner_holdout") or {}
    parts = (
        holdout.get("payload_tokens", 0)
        + holdout.get("bootstrap_tokens", 0)
        + holdout.get("instruction_tokens", 0)
    )
    if parts != holdout.get("full_tokens"):
        fail(
            "full cost does not equal payload + bootstrap + instructions "
            f"({parts} != {holdout.get('full_tokens')})"
        )
    if holdout.get("full_saving_percent") is None:
        fail("no full-cost saving was reported")
    if holdout.get("full_saving_percent", 0) > holdout.get("payload_only_saving_percent", 0) + 1e-9:
        fail("full-cost saving cannot exceed the payload-only saving")

    thresholds = results.get("thresholds", {})
    saving = holdout.get("full_saving_percent", 0.0)
    break_even = holdout.get("median_break_even_handoffs")
    expected_practical = (
        saving >= thresholds.get("practical_saving_percent", 15.0)
        and break_even is not None
        and break_even <= thresholds.get("practical_break_even_handoffs", 10)
    )
    if expected_practical != (verdict == "practical"):
        fail(f"verdict {verdict!r} disagrees with the thresholds it claims to apply")

    # The winner must really be the cheapest accepted configuration seen.
    cheapest = None
    accepted = 0
    for cycle in results.get("cycles", []):
        for evaluation in cycle.get("evaluations", []):
            if not evaluation.get("accepted"):
                continue
            accepted += 1
            cost = evaluation["holdout"]["full_tokens"]
            if cheapest is None or cost < cheapest:
                cheapest = cost
    if accepted == 0:
        fail("no configuration was accepted anywhere in the run")
    if cheapest != holdout.get("full_tokens"):
        fail(f"winner cost {holdout.get('full_tokens')} is not the cheapest accepted ({cheapest})")

    stability = results.get("stability_across_splits") or {}
    stability_runs = stability.get("runs") or []
    if not stability_runs:
        fail("the winner was never re-tested on another split")
    for row in stability_runs:
        if row.get("accepted") and not row.get("lossless"):
            fail(f"stability re-test on seed {row.get('seed')} was not lossless")
    selected_seed = (results.get("manifest") or {}).get("seed")
    if any(row.get("seed") == selected_seed for row in stability_runs):
        fail("stability re-tests must use split seeds other than the selected one")

    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    for key in ("seed", "adapter", "corpus_fingerprint", "encoding", "search_space", "train_ratio"):
        if key not in manifest:
            fail(f"run manifest is missing {key!r}")
    if manifest["encoding"] != "cl100k_base":
        fail(f"unexpected encoding {manifest['encoding']!r}")

    train_tasks = manifest.get("train", {}).get("tasks", 0)
    holdout_tasks = manifest.get("holdout", {}).get("tasks", 0)
    if train_tasks < 1 or holdout_tasks < 1:
        fail("the split must have at least one training and one held-out task")

    report = (root / "optimization_report.md").read_text(encoding="utf-8")
    for needle in ("Verdict:", "cl100k_base", "full held-out", "Transport size", "Stability across splits"):
        if needle not in report:
            fail(f"the report does not mention {needle!r}")

    print(
        f"release ok: verdict={verdict} "
        f"full_saving={saving:.2f}% accepted_configs={accepted} charts={len(charts)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
