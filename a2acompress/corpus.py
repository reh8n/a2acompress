"""Corpus loading and the train / held-out split.

The split is by complete task trajectory, never by individual handoff.  A task
is assigned by a seeded shuffle of its identifier, so the same seed and the
same corpus always produce the same split, and no part of a held-out
trajectory can leak into dictionary training.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from . import adapters
from .canonical import canonical_json, group_by_task


@dataclass
class Corpus:
    name: str
    sessions: dict[str, list[dict[str, Any]]]

    @property
    def tasks(self) -> list[str]:
        return sorted(self.sessions)

    @property
    def records(self) -> list[dict[str, Any]]:
        return [record for task in self.tasks for record in self.sessions[task]]

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for task in self.tasks:
            for record in self.sessions[task]:
                digest.update(canonical_json(record).encode("utf-8"))
                digest.update(b"\n")
        return digest.hexdigest()


@dataclass
class Split:
    train: Corpus
    holdout: Corpus
    seed: int
    train_ratio: float

    def assert_disjoint(self) -> None:
        overlap = set(self.train.sessions) & set(self.holdout.sessions)
        if overlap:
            raise ValueError(f"train and held-out share tasks: {sorted(overlap)[:5]}")


def load_corpus(adapter: str, source: Path | None = None, limit: int | None = None,
                seed: int = 7) -> Corpus:
    records = adapters.load(adapter, source=source, limit=limit, seed=seed)
    sessions = group_by_task(records)
    if not sessions:
        raise ValueError(f"adapter {adapter!r} produced no sessions from {source}")
    return Corpus(name=adapter, sessions=sessions)


def split_by_task(corpus: Corpus, train_ratio: float = 0.8, seed: int = 7) -> Split:
    if not 0.05 <= train_ratio <= 0.95:
        raise ValueError("train_ratio must be between 0.05 and 0.95")
    tasks = corpus.tasks
    order = list(tasks)
    random.Random(seed).shuffle(order)
    cut = max(1, int(round(len(order) * train_ratio)))
    cut = min(cut, len(order) - 1) if len(order) > 1 else cut
    train_tasks = set(order[:cut])
    holdout_tasks = set(order[cut:])

    split = Split(
        train=Corpus(f"{corpus.name}:train", {task: corpus.sessions[task] for task in sorted(train_tasks)}),
        holdout=Corpus(f"{corpus.name}:holdout", {task: corpus.sessions[task] for task in sorted(holdout_tasks)}),
        seed=seed,
        train_ratio=train_ratio,
    )
    split.assert_disjoint()
    return split


def session_list(corpus: Corpus) -> list[list[dict[str, Any]]]:
    return [corpus.sessions[task] for task in corpus.tasks]


def describe(corpus: Corpus) -> dict[str, Any]:
    kinds: dict[str, int] = {}
    for record in corpus.records:
        kinds[record["kind"]] = kinds.get(record["kind"], 0) + 1
    handoffs = sum(len(records) for records in corpus.sessions.values())
    return {
        "name": corpus.name,
        "tasks": len(corpus.sessions),
        "handoffs": handoffs,
        "handoffs_per_task": round(handoffs / max(1, len(corpus.sessions)), 2),
        "kinds": dict(sorted(kinds.items())),
        "fingerprint": corpus.fingerprint()[:16],
    }


def write_jsonl(records: Sequence[dict[str, Any]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(canonical_json(record))
            handle.write("\n")
