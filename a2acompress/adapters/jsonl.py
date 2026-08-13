"""Local JSON Lines adapter.

Two shapes are accepted:

1. Already-canonical records, one JSON object per line, each carrying at least
   `task` and `kind`.
2. Loose agent messages, one JSON object per line, with `task`/`session`/
   `conversation_id` grouping and a `role`/`content` pair.  These are mapped
   onto `message` handoffs so an arbitrary transcript can be benchmarked
   without writing an adapter.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..canonical import KINDS, renumber

TASK_KEYS = ("task", "task_id", "session", "session_id", "conversation_id", "trajectory")


def load(source: Path, limit: int | None = None) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    with Path(source).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{source}:{line_number + 1}: {error}") from error
            if not isinstance(item, dict):
                item = {"kind": "message", "body": {"text": str(item)}}
            task = _task_of(item)
            if task not in grouped:
                if limit is not None and len(order) >= limit:
                    continue
                grouped[task] = []
                order.append(task)
            grouped[task].append(_normalise(item, task))

    records: list[dict[str, Any]] = []
    for task in order:
        records.extend(renumber(grouped[task]))
    return records


def _task_of(item: dict[str, Any]) -> str:
    for key in TASK_KEYS:
        value = item.get(key)
        if value not in (None, ""):
            return str(value)
    return "task0"


def _normalise(item: dict[str, Any], task: str) -> dict[str, Any]:
    kind = item.get("kind")
    if kind in KINDS:
        record = dict(item)
        record["task"] = task
        record.setdefault("from", item.get("role", "agent"))
        record.setdefault("to", "agent")
        record.setdefault("body", {})
        return record
    role = str(item.get("role") or item.get("from") or "agent")
    content = item.get("content")
    if content is None:
        content = item.get("text") or item.get("message") or ""
    if not isinstance(content, str):
        content = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return {
        "task": task,
        "kind": "message",
        "from": role,
        "to": str(item.get("to") or "agent"),
        "body": {"text": content},
    }
