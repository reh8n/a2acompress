"""Canonical A2A record model.

Every source message — whatever its origin format — is normalized into one
canonical record shape before anything else happens.  Correctness in this
project is defined against this shape: `decode(encode(record))` must produce a
byte-for-byte identical canonical JSON string.

A canonical record has exactly these top-level keys:

    task    trajectory / task identifier (string)
    seq     0-based position inside the task (int)
    kind    one of KINDS
    from    sending agent name (string)
    to      receiving agent name (string)
    id      handoff identifier (string)
    parent  identifier of the handoff this answers ("" when none)
    refs    list of identifiers this handoff points at
    body    kind-specific payload, keys restricted to the kind's schema plus
            arbitrary extra keys (extras survive the round trip verbatim)
"""

from __future__ import annotations

import json
from typing import Any, Iterable

KINDS: tuple[str, ...] = (
    "plan",
    "message",
    "tool_call",
    "tool_result",
    "status",
    "artifact",
    "review",
    "error",
    "final",
)

# One character per kind keeps the wire format's first field to a single token.
KIND_CODES: dict[str, str] = {
    "plan": "p",
    "message": "m",
    "tool_call": "c",
    "tool_result": "r",
    "status": "s",
    "artifact": "a",
    "review": "v",
    "error": "e",
    "final": "f",
}
CODE_KINDS: dict[str, str] = {code: kind for kind, code in KIND_CODES.items()}

# Ordered per kind.  Order is the wire order, so it must never be sorted at
# encode time; `positional_body` depends on both sides agreeing on it.
# Each entry is (field name, short key, default value).
BODY_SCHEMA: dict[str, tuple[tuple[str, str, Any], ...]] = {
    "plan": (
        ("goal", "g", ""),
        ("steps", "s", []),
        ("constraints", "c", []),
    ),
    "message": (
        ("text", "t", ""),
    ),
    "tool_call": (
        ("tool", "n", ""),
        ("args", "a", {}),
        ("call_id", "i", ""),
    ),
    "tool_result": (
        ("call_id", "i", ""),
        ("status", "s", "ok"),
        ("output", "o", ""),
        ("error", "e", ""),
    ),
    "status": (
        ("state", "s", ""),
        ("note", "n", ""),
    ),
    "artifact": (
        ("key", "k", ""),
        ("media", "m", "text"),
        ("content", "c", ""),
    ),
    "review": (
        ("verdict", "v", ""),
        ("findings", "f", []),
        ("note", "n", ""),
    ),
    "error": (
        ("code", "c", ""),
        ("message", "m", ""),
        ("fatal", "x", False),
    ),
    "final": (
        ("answer", "a", ""),
        ("status", "s", "ok"),
    ),
}

TOP_LEVEL_KEYS: tuple[str, ...] = (
    "task",
    "seq",
    "kind",
    "from",
    "to",
    "id",
    "parent",
    "refs",
    "body",
)


class CanonicalError(ValueError):
    """Raised when a source message cannot be represented canonically."""


def default_body(kind: str) -> dict[str, Any]:
    return {name: _copy(default) for name, _short, default in BODY_SCHEMA[kind]}


def _copy(value: Any) -> Any:
    if isinstance(value, list):
        return list(value)
    if isinstance(value, dict):
        return dict(value)
    return value


def canonicalize(record: dict[str, Any]) -> dict[str, Any]:
    """Return the canonical form of one record.

    Missing schema fields are filled with their declared defaults so that the
    canonical record is fully explicit.  That is what makes default omission on
    the wire safe: the decoder can always restore an omitted field.
    """
    kind = record.get("kind")
    if kind not in BODY_SCHEMA:
        raise CanonicalError(f"unknown kind: {kind!r}")

    seq = record.get("seq", 0)
    if not isinstance(seq, int) or isinstance(seq, bool):
        raise CanonicalError(f"seq must be an int, got {seq!r}")

    body_in = record.get("body") or {}
    if not isinstance(body_in, dict):
        raise CanonicalError("body must be an object")

    body = default_body(kind)
    for name, _short, _default in BODY_SCHEMA[kind]:
        if name in body_in:
            body[name] = body_in[name]
    for name, value in body_in.items():
        if name not in body:
            body[name] = value

    canonical = {
        "task": str(record.get("task", "")),
        "seq": seq,
        "kind": kind,
        "from": str(record.get("from", "")),
        "to": str(record.get("to", "")),
        "id": str(record.get("id") or f"m{seq}"),
        "parent": str(record.get("parent") or ""),
        "refs": [str(ref) for ref in (record.get("refs") or [])],
        "body": body,
    }
    # Round-tripping through JSON here guarantees the record only holds types
    # the wire format is allowed to carry.
    try:
        json.dumps(canonical, ensure_ascii=False)
    except (TypeError, ValueError) as error:  # pragma: no cover - defensive
        raise CanonicalError(f"record is not JSON serialisable: {error}") from error
    return canonical


def canonical_json(record: dict[str, Any]) -> str:
    """Deterministic JSON text used for correctness comparison and baselines."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_payload(records: Iterable[dict[str, Any]]) -> str:
    """The uncompressed baseline: one canonical JSON object per line."""
    return "\n".join(canonical_json(record) for record in records)


def group_by_task(records: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group records into sessions, preserving `seq` order inside each task."""
    sessions: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        sessions.setdefault(record["task"], []).append(record)
    for task, items in sessions.items():
        items.sort(key=lambda item: item["seq"])
    return sessions


def renumber(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign dense `seq` values and default ids/parents.

    Records that already carry explicit ids keep them; the wire format simply
    stops being able to omit them.
    """
    out: list[dict[str, Any]] = []
    previous_id = ""
    for index, record in enumerate(records):
        item = dict(record)
        item["seq"] = index
        item.setdefault("id", f"m{index}")
        if not item.get("id"):
            item["id"] = f"m{index}"
        if "parent" not in item or item["parent"] is None:
            item["parent"] = previous_id
        previous_id = item["id"]
        out.append(canonicalize(item))
    return out
