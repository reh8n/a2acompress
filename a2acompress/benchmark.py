"""Held-out benchmarking.

One `Configuration` is a protocol variant plus optional dictionary parameters.
Evaluating it means: build the dictionary from the *training* split only,
verify every held-out session round-trips exactly, then account for the full
token cost of the held-out split.

A configuration that fails verification is recorded as rejected and never
competes for the winner slot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from . import tokens
from .corpus import Split, session_list
from .costs import instruction_cost, score_session, summarise
from .dictionary import CandidatePool, Dictionary
from .protocol import ProtocolOptions, encode_session, session_features
from .verify import verify_corpus

#: The search grid required by the project brief (4/6/8/12), plus n=16: deep-
#: mining experiments showed longer catalog boilerplate spans pay off at 16
#: while 24 and 32 lose to pruning.
NGRAM_LENGTHS: tuple[int, ...] = (4, 6, 8, 12, 16)
MIN_FREQUENCIES: tuple[int, ...] = (2, 3, 5)
VOCABULARY_BUDGETS: tuple[int, ...] = (0, 100, 500, 1_000, 5_000, 10_000)


@dataclass(frozen=True)
class Configuration:
    strategy: str  # "fixed_schema" or "learned_dictionary"
    options: ProtocolOptions
    max_ngram: int = 0
    min_frequency: int = 0
    vocabulary_budget: int = 0

    @property
    def label(self) -> str:
        if self.strategy == "fixed_schema":
            return "fixed-schema"
        return f"dict n{self.max_ngram} f{self.min_frequency} v{self.vocabulary_budget}"

    def to_json(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "label": self.label,
            "max_ngram": self.max_ngram,
            "min_frequency": self.min_frequency,
            "vocabulary_budget": self.vocabulary_budget,
            "protocol": self.options.to_json(),
        }


@dataclass
class Evaluation:
    configuration: Configuration
    accepted: bool
    reason: str
    dictionary_size: int
    dictionary_used: int
    verification: dict[str, Any]
    summary: dict[str, Any] | None
    cycle: int = 0
    index: int = 0

    @property
    def full_tokens(self) -> int:
        if not self.accepted or self.summary is None:
            return 1 << 62
        return int(self.summary["full_tokens"])

    def to_json(self) -> dict[str, Any]:
        payload = {
            "cycle": self.cycle,
            "index": self.index,
            "configuration": self.configuration.to_json(),
            "accepted": self.accepted,
            "reason": self.reason,
            "dictionary_size": self.dictionary_size,
            "dictionary_entries_used_on_holdout": self.dictionary_used,
            "verification": self.verification,
        }
        if self.summary is not None:
            payload["holdout"] = {
                key: value for key, value in self.summary.items() if key != "per_session"
            }
        return payload


def grid(options: ProtocolOptions,
         ngrams: Sequence[int] = NGRAM_LENGTHS,
         frequencies: Sequence[int] = MIN_FREQUENCIES,
         budgets: Sequence[int] = VOCABULARY_BUDGETS) -> list[Configuration]:
    """Fixed compact schema plus every learned-dictionary combination."""
    configurations = [Configuration(strategy="fixed_schema", options=options)]
    for max_ngram in ngrams:
        for min_frequency in frequencies:
            for budget in budgets:
                if budget <= 0:
                    continue  # budget 0 is the fixed-schema run, evaluated once
                configurations.append(
                    Configuration(
                        strategy="learned_dictionary",
                        options=options,
                        max_ngram=max_ngram,
                        min_frequency=min_frequency,
                        vocabulary_budget=budget,
                    )
                )
    return configurations


def training_lines(split: Split, options: ProtocolOptions) -> list[str]:
    """Payload lines from the training split only.

    Dictionary mining sees exactly these strings, which is what keeps held-out
    trajectories out of the dictionary.
    """
    lines: list[str] = []
    for records in session_list(split.train):
        encoded = encode_session(records, options, None)
        lines.extend(encoded.payload.split("\n"))
    return lines


def prune_dictionary(dictionary: Dictionary, split: Split, options: ProtocolOptions) -> Dictionary:
    """Drop entries that do not pay for themselves on the training split.

    An entry earns `uses * (entry tokens - placeholder tokens)` and costs one
    bootstrap line wherever that line has to be shipped: in every session under
    an eager bootstrap, only in the sessions that use it under a lazy one.
    Entries with a non-positive balance are removed.  Measured on training
    sessions only.
    """
    if not len(dictionary):
        return dictionary

    total_uses: dict[int, int] = {}
    sessions_using: dict[int, int] = {}
    session_count = 0
    for records in session_list(split.train):
        session_count += 1
        _payload, uses = _session_uses(records, options, dictionary)
        for index, count in uses.items():
            total_uses[index] = total_uses.get(index, 0) + count
            sessions_using[index] = sessions_using.get(index, 0) + 1

    session_count = max(1, session_count)
    placeholder = dictionary.placeholder_tokens
    kept = []
    for index, entry in enumerate(dictionary.entries):
        uses = total_uses.get(index, 0)
        if uses == 0:
            continue
        gain = uses * max(0, entry.token_length - placeholder)
        line_cost = tokens.count(entry.text) + 2  # code, separator, newline
        shipped = sessions_using.get(index, 0) if options.lazy_bootstrap else session_count
        if gain <= line_cost * shipped:
            continue
        kept.append(entry)
    return Dictionary(
        entries=kept,
        prefix=dictionary.prefix,
        max_ngram=dictionary.max_ngram,
        min_frequency=dictionary.min_frequency,
        budget=dictionary.budget,
    )


def _session_uses(records, options: ProtocolOptions, dictionary: Dictionary) -> tuple[str, dict[int, int]]:
    """Encode one session and report how often each dictionary entry was used."""
    plain = encode_session(records, options, None).payload
    uses: dict[int, int] = {}
    for line in plain.split("\n"):
        _substituted, line_uses = dictionary.apply(line)
        for index, count in line_uses.items():
            uses[index] = uses.get(index, 0) + count
    return plain, uses


def evaluate(
    configuration: Configuration,
    split: Split,
    pool: CandidatePool | None,
) -> Evaluation:
    options = configuration.options
    dictionary: Dictionary | None = None
    if configuration.strategy == "learned_dictionary":
        if pool is None:
            return Evaluation(configuration, False, "no_candidate_pool", 0, 0, {}, None)
        dictionary = pool.build(
            max_ngram=configuration.max_ngram,
            min_frequency=configuration.min_frequency,
            budget=configuration.vocabulary_budget,
        )
        if options.prune_unprofitable:
            dictionary = prune_dictionary(dictionary, split, options)
        if not len(dictionary):
            return Evaluation(
                configuration, False, "no_dictionary_entries_after_filters", 0, 0, {}, None
            )

    holdout_sessions = session_list(split.holdout)
    verification = verify_corpus(holdout_sessions, options, dictionary)
    if not verification.ok:
        return Evaluation(
            configuration,
            False,
            f"failed_verification:{verification.failures[0].reason}",
            len(dictionary) if dictionary else 0,
            0,
            verification.to_json(),
            None,
        )

    # Full (unfiltered) instruction text; the per-session cost may be lower
    # under minimal_instructions, but shared accounting always uses this.
    instructions = instruction_cost(options, dictionary)
    costs = []
    used_union: set[int] = set()
    for records in holdout_sessions:
        encoded = encode_session(records, options, dictionary)
        used_union.update(encoded.used_entries)
        if options.minimal_instructions:
            per_session = instruction_cost(
                options, dictionary, session_features(records, encoded)
            )
        else:
            per_session = instructions
        costs.append(score_session(records, options, dictionary, per_session, encoded))

    shared_overhead = instructions
    if dictionary is not None and len(dictionary):
        shared_block = dictionary.bootstrap_text(
            used=sorted(used_union) if options.lazy_bootstrap else None,
            compact=options.compact_bootstrap,
        )
        shared_overhead += tokens.count(shared_block)

    summary = summarise(costs, shared_overhead_tokens=shared_overhead)
    return Evaluation(
        configuration,
        True,
        "ok",
        len(dictionary) if dictionary else 0,
        len(used_union),
        verification.to_json(),
        summary.to_json(),
    )


def run_grid(
    split: Split,
    options: ProtocolOptions,
    pool: CandidatePool | None,
    configurations: Iterable[Configuration] | None = None,
    cycle: int = 0,
    progress: Any = None,
) -> list[Evaluation]:
    evaluations: list[Evaluation] = []
    items = list(configurations) if configurations is not None else grid(options)
    for index, configuration in enumerate(items, start=1):
        evaluation = evaluate(configuration, split, pool)
        evaluation.cycle = cycle
        evaluation.index = index
        evaluations.append(evaluation)
        if progress is not None:
            progress(evaluation, index, len(items))
    return evaluations


def best(evaluations: Sequence[Evaluation]) -> Evaluation | None:
    accepted = [item for item in evaluations if item.accepted and item.summary is not None]
    if not accepted:
        return None
    return min(
        accepted,
        key=lambda item: (
            item.full_tokens,
            item.configuration.vocabulary_budget,
            item.configuration.label,
        ),
    )


def diagnostics(evaluation: Evaluation, split: Split) -> dict[str, Any]:
    """Signals the optimizer uses to choose its next single improvement."""
    summary = evaluation.summary or {}
    size = max(1, evaluation.dictionary_size)
    return {
        "unused_entry_fraction": 1.0 - (evaluation.dictionary_used / size),
        "bootstrap_share": _share(summary, "bootstrap_tokens"),
        "instruction_share": _share(summary, "instruction_tokens"),
        "payload_share": _share(summary, "payload_tokens"),
        "median_break_even": summary.get("median_break_even_handoffs"),
        "never_break_even": summary.get("sessions_never_breaking_even", 0),
        "sessions": summary.get("sessions", len(split.holdout.sessions)),
        "full_saving_percent": summary.get("full_saving_percent", 0.0),
    }


def _share(summary: dict[str, Any], key: str) -> float:
    total = summary.get("full_tokens") or 0
    if not total:
        return 0.0
    return float(summary.get(key, 0)) / float(total)
