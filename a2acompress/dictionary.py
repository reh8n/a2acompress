"""Learned sequence dictionary.

This is *not* a custom tokenizer.  Entries are ordinary text spans that get
replaced by a short ASCII placeholder (`~a4`) which the tokenizer already
knows.  A model can therefore reconstruct the original text from the shipped
dictionary, and every token counted here is a token a real API would bill.

Mining runs on training-split payloads only.  The dictionary is stored with its
entries, its placeholder alphabet, and the width of its codes; nothing else is
needed to decode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from . import tokens

PREFIX = "~"
ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"
TERMINAL = "\x00"  # trie sentinel key; never a real character of an entry


@dataclass(frozen=True)
class Entry:
    text: str
    train_frequency: int
    token_length: int

    @property
    def raw_train_saving(self) -> int:
        return self.train_frequency * (self.token_length - 1)


@dataclass
class Dictionary:
    entries: list[Entry] = field(default_factory=list)
    prefix: str = PREFIX
    max_ngram: int = 0
    min_frequency: int = 0
    budget: int = 0
    _trie: dict[str, Any] | None = field(default=None, repr=False, compare=False)

    # ---------------------------------------------------------------- codes

    @property
    def code_width(self) -> int:
        if not self.entries:
            return 1
        return max(1, math.ceil(math.log(len(self.entries), 36) - 1e-12)) or 1

    def code(self, index: int) -> str:
        width = self.code_width
        digits = []
        value = index
        for _ in range(width):
            digits.append(ALPHABET[value % 36])
            value //= 36
        if value:  # pragma: no cover - guarded by code_width
            raise ValueError("dictionary index does not fit in the code width")
        return "".join(reversed(digits))

    def index_of(self, code: str) -> int:
        return int(code, 36)

    @property
    def placeholder_tokens(self) -> int:
        if not self.entries:
            return 0
        return tokens.count(self.prefix + self.code(0))

    def __len__(self) -> int:
        return len(self.entries)

    # ------------------------------------------------------------ matching

    def _build_trie(self) -> dict[str, Any]:
        if self._trie is not None:
            return self._trie
        root: dict[str, Any] = {}
        for index, entry in enumerate(self.entries):
            node = root
            for char in entry.text:
                node = node.setdefault(char, {})
            node[TERMINAL] = index
        self._trie = root
        return root

    def apply(self, text: str) -> tuple[str, dict[int, int]]:
        """Substitute dictionary spans into `text`.

        Returns the substituted text and a map of entry index -> use count.
        Literal occurrences of the prefix are doubled first, so the transform is
        exactly invertible by `reverse`.
        """
        if not self.entries:
            return text, {}
        prefix = self.prefix
        escaped = text.replace(prefix, prefix * 2)
        root = self._build_trie()
        width = self.code_width
        minimum_gain_chars = len(prefix) + width + 1

        out: list[str] = []
        uses: dict[int, int] = {}
        position = 0
        length = len(escaped)
        while position < length:
            char = escaped[position]
            if char == prefix:
                # Escaped literal prefix; always emitted as a pair.
                out.append(prefix * 2)
                position += 2
                continue
            node = root.get(char)
            if node is None:
                out.append(char)
                position += 1
                continue
            cursor = position + 1
            best_end = -1
            best_index = -1
            if TERMINAL in node:
                best_end, best_index = cursor, node[TERMINAL]
            while cursor < length:
                node = node.get(escaped[cursor])
                if node is None:
                    break
                cursor += 1
                if TERMINAL in node:
                    best_end, best_index = cursor, node[TERMINAL]
            if best_index >= 0 and (best_end - position) >= minimum_gain_chars:
                out.append(prefix + self.code(best_index))
                uses[best_index] = uses.get(best_index, 0) + 1
                position = best_end
            else:
                out.append(char)
                position += 1
        return "".join(out), uses

    def reverse(self, text: str) -> str:
        """Inverse of `apply`."""
        if not self.entries:
            return text
        prefix = self.prefix
        width = self.code_width
        out: list[str] = []
        position = 0
        length = len(text)
        while position < length:
            char = text[position]
            if char != prefix:
                out.append(char)
                position += 1
                continue
            if position + 1 < length and text[position + 1] == prefix:
                out.append(prefix)
                position += 2
                continue
            code = text[position + 1 : position + 1 + width]
            if len(code) != width:
                raise ValueError("truncated dictionary placeholder")
            index = self.index_of(code)
            if index >= len(self.entries):
                raise ValueError(f"placeholder {code!r} is not in the dictionary")
            out.append(self.entries[index].text)
            position += 1 + width
        return "".join(out)

    # ----------------------------------------------------------- bootstrap

    def bootstrap_text(self, used: Sequence[int] | None = None, compact: bool = False) -> str:
        """The dictionary block that has to travel with the payload.

        `used` restricts the block to the entries the session actually needs
        (lazy bootstrap).  Codes stay stable either way, so a lazy block must
        name its codes explicitly; a full block can leave them implicit.
        """
        if not self.entries:
            return ""
        if used is None:
            lines = [f"D{self.code_width}"]
            lines.extend(_escape_line(entry.text) for entry in self.entries)
            return "\n".join(lines)
        indices = sorted(set(used))
        if not indices:
            return ""
        lines = [f"D{self.code_width}*"]
        for index in indices:
            text = _escape_line(self.entries[index].text)
            if compact:
                lines.append(f"{self.code(index)}{text}")
            else:
                lines.append(f"{self.code(index)}={text}")
        return "\n".join(lines)

    # ---------------------------------------------------------- (de)serialise

    def to_json(self) -> dict[str, Any]:
        return {
            "prefix": self.prefix,
            "code_width": self.code_width,
            "placeholder_tokens": self.placeholder_tokens,
            "max_ngram": self.max_ngram,
            "min_frequency": self.min_frequency,
            "budget": self.budget,
            "size": len(self.entries),
            "entries": [
                {
                    "code": self.code(index),
                    "text": entry.text,
                    "train_frequency": entry.train_frequency,
                    "token_length": entry.token_length,
                }
                for index, entry in enumerate(self.entries)
            ],
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "Dictionary":
        entries = [
            Entry(
                text=item["text"],
                train_frequency=int(item.get("train_frequency", 0)),
                token_length=int(item.get("token_length", 0)),
            )
            for item in payload.get("entries", [])
        ]
        return cls(
            entries=entries,
            prefix=payload.get("prefix", PREFIX),
            max_ngram=int(payload.get("max_ngram", 0)),
            min_frequency=int(payload.get("min_frequency", 0)),
            budget=int(payload.get("budget", 0)),
        )


def _escape_line(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r")


# --------------------------------------------------------------------- mining


class CandidatePool:
    """Frequent token n-grams mined from training payloads.

    Counting every n-gram up to length 12 over a large corpus is not affordable
    in memory, so this uses the standard Apriori restriction: a length-(k+1)
    sequence can only be frequent if its length-k prefix is frequent.  One pool
    serves the whole search grid, because a smaller `max_ngram` or a larger
    `min_frequency` is only ever a filter over what was already counted.
    """

    def __init__(self, counts: dict[tuple[int, ...], int], floor: int, max_ngram: int):
        self.counts = counts
        self.floor = floor
        self.max_ngram = max_ngram

    @property
    def size(self) -> int:
        return len(self.counts)

    def build(self, max_ngram: int, min_frequency: int, budget: int, prefix: str = PREFIX) -> Dictionary:
        """Select up to `budget` entries under the given filters."""
        if budget <= 0:
            return Dictionary(entries=[], prefix=prefix, max_ngram=max_ngram,
                              min_frequency=min_frequency, budget=budget)
        placeholder_tokens = _placeholder_token_cost(prefix, budget)
        scored: list[tuple[int, int, str, str, int]] = []
        for sequence, frequency in self.counts.items():
            length = len(sequence)
            if length > max_ngram or frequency < min_frequency:
                continue
            gain_per_use = length - placeholder_tokens
            if gain_per_use <= 0:
                continue
            text = tokens.from_ids(sequence)
            if prefix in text or not text:
                continue
            scored.append((frequency * gain_per_use, length, text, text, frequency))
        # Deterministic ordering: score, then longer spans, then text.
        scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
        selected: list[Entry] = []
        seen: set[str] = set()
        for _score, length, text, _key, frequency in scored:
            if text in seen:
                continue
            seen.add(text)
            selected.append(Entry(text=text, train_frequency=frequency, token_length=length))
            if len(selected) >= budget:
                break
        return Dictionary(entries=selected, prefix=prefix, max_ngram=max_ngram,
                          min_frequency=min_frequency, budget=budget)


def _placeholder_token_cost(prefix: str, budget: int) -> int:
    width = max(1, math.ceil(math.log(max(budget, 2), 36) - 1e-12))
    return tokens.count(prefix + ALPHABET[0] * width)


def mine(payloads: Iterable[str], max_ngram: int = 12, floor: int = 2,
         level_cap: int = 400_000) -> CandidatePool:
    """Mine frequent token n-grams from training payloads.

    `floor` is the lowest frequency any level keeps; the search grid's
    `min_frequency` values must all be >= this.  `level_cap` bounds memory by
    keeping only the most frequent sequences at each level.
    """
    sequences = [tokens.to_ids(payload) for payload in payloads if payload]
    counts: dict[tuple[int, ...], int] = {}
    if not sequences:
        return CandidatePool(counts, floor, max_ngram)

    frequent_prefixes: set[tuple[int, ...]] | None = None
    for length in range(2, max_ngram + 1):
        level: dict[tuple[int, ...], int] = {}
        for ids in sequences:
            limit = len(ids) - length
            if limit < 0:
                continue
            for start in range(limit + 1):
                gram = tuple(ids[start : start + length])
                if frequent_prefixes is not None and gram[:-1] not in frequent_prefixes:
                    continue
                level[gram] = level.get(gram, 0) + 1
        level = {gram: n for gram, n in level.items() if n >= floor}
        if len(level) > level_cap:
            kept = sorted(level.items(), key=lambda row: (-row[1], row[0]))[:level_cap]
            level = dict(kept)
        if not level:
            break
        counts.update(level)
        frequent_prefixes = set(level)
    return CandidatePool(counts, floor, max_ngram)
