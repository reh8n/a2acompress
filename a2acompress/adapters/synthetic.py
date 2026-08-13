"""Deterministic synthetic A2A corpus.

Used for CI (where no downloaded dataset exists) and as the fallback corpus.
It is the only adapter that exercises every kind, including `review`, which
ToolBench trajectories do not contain.

Synthetic numbers are never the basis for a verdict; the report always labels
which corpus produced a result.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from ..canonical import renumber

GOALS = [
    "Fix the failing checkout integration test without touching unrelated modules.",
    "Add pagination to the reporting endpoint and keep the public response shape.",
    "Trace the intermittent 502 on the ingest worker and propose the narrowest fix.",
    "Migrate the session store to the new cache client behind the existing interface.",
    "Reduce cold-start latency of the pricing service without changing its API.",
]

CONSTRAINTS = [
    "Preserve the public API.",
    "Do not modify unrelated files.",
    "Run targeted tests before handoff.",
    "Report changed files, tests run, and remaining risks.",
]

TOOLS = [
    ("read_file", {"path": "src/{module}/{name}.py"}),
    ("grep", {"pattern": "{symbol}", "path": "src/{module}"}),
    ("run_tests", {"target": "tests/{module}/test_{name}.py", "quiet": True}),
    ("apply_patch", {"path": "src/{module}/{name}.py", "hunks": 1}),
    ("list_dir", {"path": "src/{module}"}),
]

MODULES = ["auth", "billing", "ingest", "pricing", "reporting"]
NAMES = ["session", "invoice", "worker", "quote", "summary"]
SYMBOLS = ["validate_session", "build_invoice", "drain_queue", "quote_price", "render_summary"]

VERDICTS = ["approve", "request_changes", "approve_with_nits"]
FINDINGS = [
    "error path returns before the audit log is written",
    "missing regression test for the empty-batch case",
    "public signature unchanged, behaviour preserved",
    "retry loop can spin when the upstream returns 429",
]


def load(count: int = 120, seed: int = 7, source: Path | None = None) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    for index in range(count):
        records.extend(_trajectory(f"syn{index:04d}", rng))
    return records


def _trajectory(task: str, rng: random.Random) -> list[dict[str, Any]]:
    module = rng.choice(MODULES)
    name = rng.choice(NAMES)
    symbol = rng.choice(SYMBOLS)
    goal = rng.choice(GOALS)
    constraints = rng.sample(CONSTRAINTS, k=rng.randint(2, len(CONSTRAINTS)))
    # A tool catalog advertises parameter *types*, not filled-in values.
    catalog = [
        {"name": tool, "parameters": {key: _json_type(value) for key, value in schema.items()}}
        for tool, schema in TOOLS
    ]

    raw: list[dict[str, Any]] = [
        {
            "task": task,
            "kind": "artifact",
            "from": "planner",
            "to": "builder",
            "body": {"key": "tool_catalog", "media": "json", "content": _dumps(catalog)},
        },
        {
            "task": task,
            "kind": "plan",
            "from": "planner",
            "to": "builder",
            "refs": ["tool_catalog"],
            "body": {
                "goal": goal,
                "steps": [
                    f"inspect src/{module}/{name}.py around {symbol}",
                    "identify the narrowest safe change",
                    f"run tests/{module}/test_{name}.py",
                ],
                "constraints": constraints,
            },
        },
        {
            "task": task,
            "kind": "message",
            "from": "builder",
            "to": "planner",
            "body": {
                "text": f"Acknowledged. I will inspect src/{module}/{name}.py near {symbol}, "
                        "identify the smallest safe change, and run targeted tests before handoff."
            },
        },
    ]

    steps = rng.randint(3, 7)
    for step in range(steps):
        tool, schema = TOOLS[step % len(TOOLS)]
        args = {
            key: value.format(module=module, name=name, symbol=symbol)
            if isinstance(value, str)
            else value
            for key, value in schema.items()
        }
        call_id = f"c{step + 1}"
        raw.append(
            {
                "task": task,
                "kind": "tool_call",
                "from": "builder",
                "to": "tools",
                "refs": ["tool_catalog"],
                "body": {"tool": tool, "args": args, "call_id": call_id},
            }
        )
        if rng.random() < 0.18:
            raw.append(
                {
                    "task": task,
                    "kind": "error",
                    "from": "tools",
                    "to": "builder",
                    "body": {
                        "code": "tool_timeout",
                        "message": f"{tool} exceeded the 30s budget on src/{module}",
                        "fatal": False,
                    },
                }
            )
            raw.append(
                {
                    "task": task,
                    "kind": "tool_result",
                    "from": "tools",
                    "to": "builder",
                    "body": {"call_id": call_id, "status": "error", "output": "", "error": "timeout"},
                }
            )
            continue
        raw.append(
            {
                "task": task,
                "kind": "tool_result",
                "from": "tools",
                "to": "builder",
                "body": {
                    "call_id": call_id,
                    "status": "ok",
                    "output": _tool_output(tool, module, name, symbol),
                    "error": "",
                },
            }
        )
        raw.append(
            {
                "task": task,
                "kind": "status",
                "from": "builder",
                "to": "planner",
                "body": {"state": "in_progress", "note": f"step {step + 1} of {steps} complete"},
            }
        )

    raw.append(
        {
            "task": task,
            "kind": "artifact",
            "from": "builder",
            "to": "reviewer",
            "body": {
                "key": "patch",
                "media": "diff",
                "content": f"--- a/src/{module}/{name}.py\n+++ b/src/{module}/{name}.py\n"
                           f"@@\n-    if not {symbol}(request):\n+    if not {symbol}(request, strict=True):\n",
            },
        }
    )
    raw.append(
        {
            "task": task,
            "kind": "review",
            "from": "reviewer",
            "to": "builder",
            "refs": ["patch"],
            "body": {
                "verdict": rng.choice(VERDICTS),
                "findings": rng.sample(FINDINGS, k=rng.randint(1, 3)),
                "note": "Checked correctness, backwards compatibility, error handling, and coverage.",
            },
        }
    )
    raw.append(
        {
            "task": task,
            "kind": "final",
            "from": "builder",
            "to": "planner",
            "refs": ["patch"],
            "body": {
                "answer": f"Changed src/{module}/{name}.py at {symbol}; "
                          f"ran tests/{module}/test_{name}.py; no unrelated files touched.",
                "status": "ok",
            },
        }
    )
    raw.append(
        {
            "task": task,
            "kind": "status",
            "from": "builder",
            "to": "planner",
            "body": {"state": "complete", "note": ""},
        }
    )
    return renumber(raw)


def _tool_output(tool: str, module: str, name: str, symbol: str) -> str:
    if tool == "read_file":
        return (
            f"def {symbol}(request):\n"
            f"    \"\"\"Validate before the side effect.\"\"\"\n"
            f"    if not request.token:\n"
            f"        raise ValueError('missing token')\n"
            f"    return _apply(request)\n"
        )
    if tool == "grep":
        return f"src/{module}/{name}.py:42:    return {symbol}(request)\n" \
               f"src/{module}/handlers.py:88:    ok = {symbol}(payload)"
    if tool == "run_tests":
        return f"3 passed, 1 failed in 2.41s\nFAILED tests/{module}/test_{name}.py::test_strict_mode"
    if tool == "apply_patch":
        return f"applied 1 hunk to src/{module}/{name}.py"
    return f"{name}.py\nhandlers.py\n__init__.py"


def _json_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    return "string"


def _dumps(value: Any) -> str:
    import json

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
