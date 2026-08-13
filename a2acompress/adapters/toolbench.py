"""ToolBench adapter.

ToolBench publishes one JSON file per answered query.  The interesting part is
`answer_generation`:

    answer_generation.function        the tool catalog offered to the agent
    answer_generation.train_messages  DFS branches; the last one is the chain
                                      that produced the answer
    answer_generation.final_answer    the delivered result
    answer_generation.finish_type     how the trajectory ended

Roles map onto A2A handoff kinds like this:

    system                      -> artifact (tool catalog) + plan
    user                        -> message
    assistant "Thought" text    -> message
    assistant function_call     -> tool_call  (Finish -> final)
    function reply              -> tool_result, plus error when it carried one
    finish_type                 -> status

ToolBench trajectories contain no reviewer, so the `review` kind is not
exercised by this corpus; the synthetic adapter covers it.

Downloaded ToolBench data is expected under a local directory and is kept out
of Git (see `.gitignore`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from ..canonical import renumber

SYSTEM_AGENT = "system"
USER_AGENT = "user"
ASSISTANT_AGENT = "assistant"
TOOL_AGENT = "tools"

CATALOG_KEY = "tool_catalog"


def iter_files(source: Path) -> list[Path]:
    source = Path(source)
    if source.is_file():
        return [source]
    return sorted(path for path in source.rglob("*.json") if path.is_file())


def load(source: Path, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    used = 0
    for path in iter_files(source):
        if limit is not None and used >= limit:
            break
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        task_records = convert(document, task_id=path.stem)
        if len(task_records) < 3:
            continue
        records.extend(task_records)
        used += 1
    return records


def convert(document: dict[str, Any], task_id: str) -> list[dict[str, Any]]:
    generation = document.get("answer_generation") or {}
    branches = generation.get("train_messages") or []
    chain = _longest(branches)
    if not chain:
        return []

    raw: list[dict[str, Any]] = []
    catalog = generation.get("function") or []
    if catalog:
        raw.append(
            {
                "task": task_id,
                "kind": "artifact",
                "from": SYSTEM_AGENT,
                "to": ASSISTANT_AGENT,
                "body": {"key": CATALOG_KEY, "media": "json", "content": _dumps(catalog)},
            }
        )

    call_counter = 0
    pending_call: str = ""
    catalog_names = {item.get("name") for item in catalog if isinstance(item, dict)}

    for message in chain:
        role = message.get("role")
        content = message.get("content")
        text = "" if content in (None, "None") else str(content)

        if role == "system":
            raw.append(
                {
                    "task": task_id,
                    "kind": "plan",
                    "from": SYSTEM_AGENT,
                    "to": ASSISTANT_AGENT,
                    "refs": [CATALOG_KEY] if catalog else [],
                    "body": {"goal": text, "steps": [], "constraints": []},
                }
            )
        elif role == "user":
            raw.append(
                {
                    "task": task_id,
                    "kind": "message",
                    "from": USER_AGENT,
                    "to": ASSISTANT_AGENT,
                    "body": {"text": text},
                }
            )
        elif role == "assistant":
            if text:
                raw.append(
                    {
                        "task": task_id,
                        "kind": "message",
                        "from": ASSISTANT_AGENT,
                        "to": USER_AGENT,
                        "body": {"text": text},
                    }
                )
            call = message.get("function_call")
            if isinstance(call, dict):
                call_counter += 1
                pending_call = f"c{call_counter}"
                name = str(call.get("name", ""))
                arguments = _parse_arguments(call.get("arguments"))
                if name == "Finish":
                    raw.append(
                        {
                            "task": task_id,
                            "kind": "final",
                            "from": ASSISTANT_AGENT,
                            "to": USER_AGENT,
                            "body": {
                                "answer": _finish_answer(arguments),
                                "status": str(arguments.get("return_type", "ok")),
                            },
                        }
                    )
                    continue
                if catalog_names and name not in catalog_names:
                    raw.append(
                        {
                            "task": task_id,
                            "kind": "error",
                            "from": ASSISTANT_AGENT,
                            "to": TOOL_AGENT,
                            "body": {
                                "code": "unknown_tool",
                                "message": name,
                                "fatal": False,
                            },
                        }
                    )
                raw.append(
                    {
                        "task": task_id,
                        "kind": "tool_call",
                        "from": ASSISTANT_AGENT,
                        "to": TOOL_AGENT,
                        "refs": [CATALOG_KEY] if catalog else [],
                        "body": {"tool": name, "args": arguments, "call_id": pending_call},
                    }
                )
        elif role == "function":
            error_text, response_text = _split_tool_output(text)
            if error_text:
                raw.append(
                    {
                        "task": task_id,
                        "kind": "error",
                        "from": TOOL_AGENT,
                        "to": ASSISTANT_AGENT,
                        "body": {"code": "tool_error", "message": error_text, "fatal": False},
                    }
                )
            raw.append(
                {
                    "task": task_id,
                    "kind": "tool_result",
                    "from": TOOL_AGENT,
                    "to": ASSISTANT_AGENT,
                    "body": {
                        "call_id": pending_call,
                        "status": "error" if error_text else "ok",
                        "output": response_text,
                        "error": "",
                    },
                }
            )

    final_answer = generation.get("final_answer")
    if isinstance(final_answer, str) and final_answer:
        raw.append(
            {
                "task": task_id,
                "kind": "final",
                "from": ASSISTANT_AGENT,
                "to": USER_AGENT,
                "body": {"answer": final_answer, "status": "ok"},
            }
        )
    finish_type = generation.get("finish_type")
    if isinstance(finish_type, str) and finish_type:
        raw.append(
            {
                "task": task_id,
                "kind": "status",
                "from": ASSISTANT_AGENT,
                "to": SYSTEM_AGENT,
                "body": {"state": finish_type, "note": ""},
            }
        )
    return renumber(raw)


def _longest(branches: Iterable[Any]) -> list[dict[str, Any]]:
    best: list[dict[str, Any]] = []
    for branch in branches:
        if isinstance(branch, list) and len(branch) > len(best):
            best = branch
    return best


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _parse_arguments(arguments: Any) -> dict[str, Any]:
    """ToolBench stores call arguments as a JSON string that is not always valid."""
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str):
        return {}
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return {"__raw__": arguments}
    return parsed if isinstance(parsed, dict) else {"__value__": parsed}


def _finish_answer(arguments: dict[str, Any]) -> str:
    for key in ("final_answer", "answer", "__raw__"):
        value = arguments.get(key)
        if isinstance(value, str) and value:
            return value
    return _dumps(arguments)


def _split_tool_output(text: str) -> tuple[str, str]:
    """Separate ToolBench's `{"error": ..., "response": ...}` envelope."""
    if not text.startswith("{"):
        return "", text
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return "", text
    if not isinstance(parsed, dict) or "error" not in parsed:
        return "", text
    error = parsed.get("error") or ""
    response = parsed.get("response")
    if not isinstance(response, str):
        response = _dumps(response)
    return (str(error), response)
