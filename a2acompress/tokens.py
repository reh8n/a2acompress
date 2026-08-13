"""Actual `cl100k_base` token counting.

Every number this project reports as a token count comes through here.  There
is no estimation, no characters-divided-by-four heuristic, and no simulated
tokenizer: the encoder is the same one used by the OpenAI GPT-4/3.5 family.
"""

from __future__ import annotations

import functools
from typing import Iterable, Sequence

import tiktoken

ENCODING_NAME = "cl100k_base"


@functools.lru_cache(maxsize=1)
def encoder() -> "tiktoken.Encoding":
    return tiktoken.get_encoding(ENCODING_NAME)


def count(text: str) -> int:
    """Actual cl100k_base token count for `text`."""
    if not text:
        return 0
    return len(encoder().encode(text, disallowed_special=()))


def count_all(texts: Iterable[str]) -> int:
    return sum(count(text) for text in texts)


def to_ids(text: str) -> list[int]:
    if not text:
        return []
    return encoder().encode(text, disallowed_special=())


def from_ids(ids: Sequence[int]) -> str:
    return encoder().decode(list(ids))
