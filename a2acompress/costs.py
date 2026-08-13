"""Full-cost token accounting.

The rule this module exists to enforce: a compact payload is never compared
against a raw payload on its own.  Every number that leaves here already
includes the reconstruction instructions and whatever dictionary material the
receiving side needs in order to read the payload.

Transport size (gzip bytes) is computed too, but kept in its own fields and
never mixed into a token figure.
"""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from . import tokens
from .canonical import canonical_json, canonical_payload
from .dictionary import Dictionary
from .protocol import (
    EncodedSession,
    ProtocolOptions,
    encode_session,
    reconstruction_instructions,
)


@dataclass
class SessionCost:
    task: str
    handoffs: int
    raw_tokens: int
    payload_tokens: int
    bootstrap_tokens: int
    update_tokens: int
    instruction_tokens: int
    full_tokens: int
    break_even_handoffs: int | None
    raw_gzip_bytes: int
    payload_gzip_bytes: int

    @property
    def saved_tokens(self) -> int:
        return self.raw_tokens - self.full_tokens


@dataclass
class CostSummary:
    sessions: int
    handoffs: int
    raw_tokens: int
    payload_tokens: int
    bootstrap_tokens: int
    update_tokens: int
    instruction_tokens: int
    full_tokens: int
    full_saving_percent: float
    payload_only_saving_percent: float
    median_break_even_handoffs: float | None
    break_even_within_10_percent: float
    sessions_never_breaking_even: int
    raw_gzip_bytes: int
    payload_gzip_bytes: int
    transport_saving_percent: float
    #: Secondary accounting: instructions and dictionary paid once for the whole
    #: held-out set instead of once per session.  Reported, never the verdict.
    shared_overhead_tokens: int = 0
    shared_full_tokens: int = 0
    shared_full_saving_percent: float = 0.0
    per_session: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _gzip_bytes(text: str) -> int:
    return len(zlib.compress(text.encode("utf-8"), 6))


def _bootstrap_prefix_tokens(
    dictionary: Dictionary | None,
    encoded: EncodedSession,
    options: ProtocolOptions,
) -> list[int]:
    """Cumulative dictionary tokens paid by the end of each handoff.

    With an eager bootstrap the whole block is paid before handoff 1.  With a
    lazy bootstrap only the entries a handoff introduces are paid at that
    handoff, which is what makes early break-even possible.
    """
    handoffs = len(encoded.handoff_payloads)
    if dictionary is None or not len(dictionary) or not encoded.bootstrap:
        return [0] * handoffs
    total = tokens.count(encoded.bootstrap)
    if not options.lazy_bootstrap:
        return [total] * handoffs

    introduced: list[int] = []
    running = 0
    for fresh in encoded.handoff_new_entries:
        if fresh:
            block = dictionary.bootstrap_text(used=fresh, compact=options.compact_bootstrap)
            running += tokens.count(block)
        introduced.append(running)
    # Charge any rounding difference (shared block header) to the first handoff.
    if introduced and introduced[-1] < total:
        difference = total - introduced[-1]
        introduced = [value + difference for value in introduced]
    return introduced[:handoffs] + [running] * max(0, handoffs - len(introduced))


def score_session(
    records: Sequence[dict[str, Any]],
    options: ProtocolOptions,
    dictionary: Dictionary | None,
    instruction_tokens: int,
    encoded: EncodedSession | None = None,
) -> SessionCost:
    """Full-cost accounting for one session."""
    if encoded is None:
        encoded = encode_session(records, options, dictionary)

    raw_lines = [canonical_json(record) for record in records]
    raw_payload = "\n".join(raw_lines)
    raw_line_tokens = [tokens.count(line) for line in raw_lines]
    raw_total = tokens.count(raw_payload)

    payload_tokens = tokens.count(encoded.payload)
    bootstrap_tokens = tokens.count(encoded.bootstrap)
    handoff_tokens = [tokens.count(line) for line in encoded.handoff_payloads]
    prefix = _bootstrap_prefix_tokens(dictionary, encoded, options)

    # Break-even: the first handoff at which the running compact cost, with all
    # fixed overhead already paid, is no worse than the running raw cost.
    break_even: int | None = None
    running_raw = 0
    running_compact = 0
    for index, handoff in enumerate(handoff_tokens):
        running_raw += raw_line_tokens[index] if index < len(raw_line_tokens) else 0
        running_compact += handoff
        paid = instruction_tokens + (prefix[index] if index < len(prefix) else 0)
        if running_compact + paid <= running_raw:
            break_even = index + 1
            break

    update_tokens = 0
    if options.lazy_bootstrap and prefix:
        update_tokens = max(0, prefix[-1] - (prefix[0] if prefix else 0))

    full_tokens = payload_tokens + bootstrap_tokens + instruction_tokens
    return SessionCost(
        task=encoded.task,
        handoffs=len(encoded.handoff_payloads),
        raw_tokens=raw_total,
        payload_tokens=payload_tokens,
        bootstrap_tokens=bootstrap_tokens,
        update_tokens=update_tokens,
        instruction_tokens=instruction_tokens,
        full_tokens=full_tokens,
        break_even_handoffs=break_even,
        raw_gzip_bytes=_gzip_bytes(raw_payload),
        payload_gzip_bytes=_gzip_bytes(encoded.payload + encoded.bootstrap),
    )


def summarise(costs: Sequence[SessionCost], shared_overhead_tokens: int = 0) -> CostSummary:
    if not costs:
        raise ValueError("no sessions to summarise")
    raw = sum(cost.raw_tokens for cost in costs)
    payload = sum(cost.payload_tokens for cost in costs)
    bootstrap = sum(cost.bootstrap_tokens for cost in costs)
    updates = sum(cost.update_tokens for cost in costs)
    instructions = sum(cost.instruction_tokens for cost in costs)
    full = sum(cost.full_tokens for cost in costs)
    raw_gzip = sum(cost.raw_gzip_bytes for cost in costs)
    payload_gzip = sum(cost.payload_gzip_bytes for cost in costs)

    # Sessions that never break even count as infinity so they cannot be
    # quietly dropped from the median.
    break_evens = [cost.break_even_handoffs for cost in costs]
    ordered = sorted(float(value) if value is not None else float("inf") for value in break_evens)
    middle = len(ordered) // 2
    raw_median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    median = None if raw_median == float("inf") else raw_median
    never = sum(1 for value in break_evens if value is None)
    within_10 = sum(1 for value in break_evens if value is not None and value <= 10)

    return CostSummary(
        sessions=len(costs),
        handoffs=sum(cost.handoffs for cost in costs),
        raw_tokens=raw,
        payload_tokens=payload,
        bootstrap_tokens=bootstrap,
        update_tokens=updates,
        instruction_tokens=instructions,
        full_tokens=full,
        full_saving_percent=_percent(raw, full),
        payload_only_saving_percent=_percent(raw, payload),
        median_break_even_handoffs=median,
        break_even_within_10_percent=100.0 * within_10 / len(costs),
        sessions_never_breaking_even=never,
        raw_gzip_bytes=raw_gzip,
        payload_gzip_bytes=payload_gzip,
        transport_saving_percent=_percent(raw_gzip, payload_gzip),
        shared_overhead_tokens=shared_overhead_tokens,
        shared_full_tokens=payload + shared_overhead_tokens,
        shared_full_saving_percent=_percent(raw, payload + shared_overhead_tokens),
        per_session=[
            {
                "task": cost.task,
                "handoffs": cost.handoffs,
                "raw_tokens": cost.raw_tokens,
                "full_tokens": cost.full_tokens,
                "break_even_handoffs": cost.break_even_handoffs,
            }
            for cost in costs
        ],
    )


def _percent(baseline: int, candidate: int) -> float:
    if baseline <= 0:
        return 0.0
    return 100.0 * (baseline - candidate) / baseline


def instruction_cost(
    options: ProtocolOptions,
    dictionary: Dictionary | None,
    features: dict[str, Any] | None = None,
) -> int:
    return tokens.count(reconstruction_instructions(options, dictionary, features))


def raw_reference(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Baseline reference numbers for reporting."""
    compact = canonical_payload(records)
    import json as _json

    pretty = "\n".join(
        _json.dumps(record, sort_keys=True, indent=2, ensure_ascii=False) for record in records
    )
    return {
        "canonical_json_tokens": tokens.count(compact),
        "pretty_json_tokens": tokens.count(pretty),
    }
