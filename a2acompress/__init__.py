"""a2acompress - lossless agent-to-agent protocol compression, honestly measured.

The package answers one question with real numbers: how many actual
`cl100k_base` tokens does a full agent-to-agent handoff stream cost before and
after a compact, reversible protocol - counting every token the receiving model
needs, including the protocol instructions and any learned dictionary.

It does not simulate a tokenizer.  Nothing here invents token IDs.
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "canonical",
    "corpus",
    "costs",
    "dictionary",
    "protocol",
    "verify",
]
