"""Dataset adapters.

An adapter turns some source corpus into canonical A2A records grouped by task.
Adapters never touch the protocol; they only decide what counts as a handoff.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from . import jsonl, synthetic, toolbench

Adapter = Callable[..., list[dict[str, Any]]]

ADAPTERS: dict[str, Adapter] = {
    "toolbench": toolbench.load,
    "jsonl": jsonl.load,
    "synthetic": synthetic.load,
}


def load(name: str, source: Path | None = None, limit: int | None = None,
         seed: int = 7) -> list[dict[str, Any]]:
    if name not in ADAPTERS:
        raise KeyError(f"unknown adapter {name!r}; expected one of {sorted(ADAPTERS)}")
    if name == "synthetic":
        return synthetic.load(count=limit or 120, seed=seed)
    if source is None:
        raise ValueError(f"adapter {name!r} needs a --source path")
    return ADAPTERS[name](source, limit=limit)


__all__ = ["ADAPTERS", "load", "jsonl", "synthetic", "toolbench"]
