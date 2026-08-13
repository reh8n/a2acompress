"""The bounded build - test - benchmark - improve loop.

The loop is finite by construction:

* cycle 0 evaluates protocol v1 across the whole search grid
* each later cycle switches on exactly one improvement, chosen from diagnostics
  of the current winner, and re-runs correctness *and* the whole grid
* it stops after two consecutive cycles that fail to improve full held-out cost
  by at least 2%, after 10 improvement cycles, or when no improvement is left

It always terminates with one selected configuration and a verdict.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import __version__, tokens
from .benchmark import (
    Configuration,
    Evaluation,
    MIN_FREQUENCIES,
    NGRAM_LENGTHS,
    VOCABULARY_BUDGETS,
    best,
    diagnostics,
    evaluate,
    grid,
    run_grid,
    training_lines,
)
from .corpus import Corpus, Split, describe, session_list, split_by_task
from .dictionary import CandidatePool, Dictionary, mine
from .costs import instruction_cost
from .protocol import (
    IMPROVEMENT_FAMILY,
    IMPROVEMENT_FLAGS,
    PROTOCOL_VERSION,
    ProtocolOptions,
    encode_session,
    reconstruction_instructions,
)
from .verify import verify_corpus

#: A winner is only called `practical` when it clears both of these.
PRACTICAL_SAVING_PERCENT = 15.0
PRACTICAL_BREAK_EVEN_HANDOFFS = 10

MIN_CYCLE_IMPROVEMENT_PERCENT = 2.0
MAX_IMPROVEMENT_CYCLES = 10
NO_IMPROVEMENT_PATIENCE = 2


@dataclass
class Cycle:
    index: int
    enabled_flag: str | None
    reason: str
    options: ProtocolOptions
    evaluations: list[Evaluation] = field(default_factory=list)
    winner: Evaluation | None = None
    improvement_percent: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "cycle": self.index,
            "enabled_flag": self.enabled_flag,
            "reason": self.reason,
            "protocol": self.options.to_json(),
            "configurations_evaluated": len(self.evaluations),
            "configurations_accepted": sum(1 for item in self.evaluations if item.accepted),
            "winner": self.winner.to_json() if self.winner else None,
            "improvement_percent_vs_previous_cycle": round(self.improvement_percent, 4),
            "evaluations": [item.to_json() for item in self.evaluations],
        }


@dataclass
class OptimizationRun:
    manifest: dict[str, Any]
    cycles: list[Cycle]
    winner: Evaluation
    winner_dictionary: Dictionary | None
    verdict: str
    verdict_reasons: list[str]
    stop_reason: str
    baseline: Evaluation | None
    elapsed_seconds: float
    stability: dict[str, Any] = field(default_factory=dict)
    dictionary_overlap: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        summary = self.winner.summary or {}
        return {
            "scope": (
                "Lossless A2A protocol compression measured in actual cl100k_base tokens. "
                "Every reported saving includes protocol instructions and dictionary overhead."
            ),
            "manifest": self.manifest,
            "verdict": self.verdict,
            "verdict_reasons": self.verdict_reasons,
            "stop_reason": self.stop_reason,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "cycles_completed": len(self.cycles),
            "configurations_evaluated": sum(len(cycle.evaluations) for cycle in self.cycles),
            "baseline_v1": self.baseline.to_json() if self.baseline else None,
            "winner": self.winner.to_json(),
            "winner_holdout": summary,
            "stability_across_splits": self.stability,
            "winner_dictionary_overlap": self.dictionary_overlap,
            "thresholds": {
                "practical_saving_percent": PRACTICAL_SAVING_PERCENT,
                "practical_break_even_handoffs": PRACTICAL_BREAK_EVEN_HANDOFFS,
                "min_cycle_improvement_percent": MIN_CYCLE_IMPROVEMENT_PERCENT,
                "max_improvement_cycles": MAX_IMPROVEMENT_CYCLES,
            },
            "cycles": [cycle.to_json() for cycle in self.cycles],
        }


def build_manifest(
    corpus: Corpus,
    split: Split,
    seed: int,
    adapter: str,
    source: Path | None,
    limit: int | None,
    ngrams: tuple[int, ...],
    frequencies: tuple[int, ...],
    budgets: tuple[int, ...],
) -> dict[str, Any]:
    """Everything needed to reproduce a run."""
    return {
        "tool": "a2acompress",
        "tool_version": __version__,
        "protocol_version": PROTOCOL_VERSION,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "encoding": tokens.ENCODING_NAME,
        "seed": seed,
        "adapter": adapter,
        "source": str(source) if source else None,
        "task_limit": limit,
        "train_ratio": split.train_ratio,
        "corpus_fingerprint": corpus.fingerprint(),
        "corpus": describe(corpus),
        "train": describe(split.train),
        "holdout": describe(split.holdout),
        "search_space": {
            "ngram_lengths": list(ngrams),
            "min_frequencies": list(frequencies),
            "vocabulary_budgets": list(budgets),
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


#: How many training sessions the improvement probe measures on.  The probe
#: never touches held-out data: which improvement to try next is a modelling
#: decision, and modelling decisions are made on training data only.
PROBE_SESSIONS = 12

#: Flags that change the encoded payload, so a probe has to re-mine for them.
_ENCODING_FLAGS = (
    "short_keys",
    "omit_defaults",
    "implicit_ids",
    "value_refs",
    "min_ref_chars",
    "positional_body",
    "packed_header",
    "aggressive_refs",
)


def _probe_split(split: Split, count: int) -> Split:
    tasks = split.train.tasks[:count]
    return Split(
        train=Corpus(f"{split.train.name}:probe", {task: split.train.sessions[task] for task in tasks}),
        holdout=split.holdout,
        seed=split.seed,
        train_ratio=split.train_ratio,
    )


def _probe_dictionary(
    configuration: Configuration,
    options: ProtocolOptions,
    probe: Split,
    pool: CandidatePool | None,
    remine: bool,
) -> Dictionary | None:
    if configuration.strategy != "learned_dictionary":
        return None
    source = pool
    if remine or source is None:
        source = mine(training_lines(probe, options), max_ngram=configuration.max_ngram, floor=2)
    dictionary = source.build(
        max_ngram=configuration.max_ngram,
        min_frequency=configuration.min_frequency,
        budget=configuration.vocabulary_budget,
    )
    if options.prune_unprofitable and len(dictionary):
        from .benchmark import prune_dictionary

        dictionary = prune_dictionary(dictionary, probe, options)
    return dictionary


def _probe_cost(probe: Split, options: ProtocolOptions, dictionary: Dictionary | None) -> int:
    instructions = instruction_cost(options, dictionary)
    total = 0
    for records in session_list(probe.train):
        encoded = encode_session(records, options, dictionary)
        total += tokens.count(encoded.payload) + tokens.count(encoded.bootstrap) + instructions
    return total


def choose_improvement(
    winner: Evaluation,
    dictionary_winner: Evaluation | None,
    split: Split,
    options: ProtocolOptions,
    used: set[str],
    pool: CandidatePool | None,
) -> tuple[str | None, str]:
    """Pick exactly one focused improvement, ranked by a training-set probe.

    Diagnostics alone are not enough: the overall winner is often the
    dictionary-free configuration, whose diagnostics can never ask for a
    dictionary fix.  So the probe measures each untried flag against *both* the
    current winner and the best learned-dictionary configuration, and takes
    whichever shows the larger training-set gain.  Ties fall back to the
    declared flag order.
    """
    remaining = [flag for flag in IMPROVEMENT_FLAGS if flag not in used]
    if not remaining:
        return None, "every available improvement has been applied"

    probe = _probe_split(split, PROBE_SESSIONS)
    signals = diagnostics(winner, split)
    bases = [winner.configuration]
    if dictionary_winner is not None and dictionary_winner.configuration.strategy == "learned_dictionary":
        bases.append(dictionary_winner.configuration)

    scored: list[tuple[float, int, str, str]] = []
    for flag in remaining:
        best_gain = 0.0
        best_base = bases[0]
        remine = flag in _ENCODING_FLAGS
        for configuration in bases:
            before_dictionary = _probe_dictionary(configuration, options, probe, pool, False)
            before = _probe_cost(probe, options, before_dictionary)
            after_options = options.with_flag(flag, True)
            after_dictionary = _probe_dictionary(configuration, after_options, probe, pool, remine)
            after = _probe_cost(probe, after_options, after_dictionary)
            gain = (before - after) / before if before else 0.0
            if gain > best_gain:
                best_gain, best_base = gain, configuration
        scored.append((best_gain, IMPROVEMENT_FLAGS.index(flag), flag, best_base.label))

    scored.sort(key=lambda row: (-row[0], row[1]))
    gain, _order, flag, base_label = scored[0]
    family = IMPROVEMENT_FAMILY.get(flag, "protocol")
    if gain <= 0:
        return flag, (
            f"{family}: no untried improvement probes positive on training data; "
            f"trying `{flag}` to confirm"
        )
    return flag, (
        f"{family}: `{flag}` cuts training-set full cost by {gain:.1%} on `{base_label}` "
        f"(payload is {signals['payload_share']:.0%} of the winner's full cost, "
        f"bootstrap {signals['bootstrap_share']:.0%})"
    )


def optimize(
    corpus: Corpus,
    seed: int = 7,
    train_ratio: float = 0.8,
    adapter: str = "synthetic",
    source: Path | None = None,
    limit: int | None = None,
    ngrams: tuple[int, ...] = NGRAM_LENGTHS,
    frequencies: tuple[int, ...] = MIN_FREQUENCIES,
    budgets: tuple[int, ...] = VOCABULARY_BUDGETS,
    max_cycles: int = MAX_IMPROVEMENT_CYCLES,
    log: Callable[[str], None] = print,
) -> OptimizationRun:
    started = time.time()
    split = split_by_task(corpus, train_ratio=train_ratio, seed=seed)
    split.assert_disjoint()
    manifest = build_manifest(corpus, split, seed, adapter, source, limit, ngrams, frequencies, budgets)

    log(
        f"corpus {corpus.name}: {len(corpus.sessions)} tasks -> "
        f"{len(split.train.sessions)} train / {len(split.holdout.sessions)} held out"
    )

    options = ProtocolOptions()
    used_flags: set[str] = set()
    cycles: list[Cycle] = []
    baseline_winner: Evaluation | None = None
    best_so_far: Evaluation | None = None
    stale_cycles = 0
    stop_reason = "completed all cycles"
    pool_cache: dict[str, CandidatePool] = {}

    cycle_index = 0
    enabled_flag: str | None = None
    reason = "protocol v1 baseline"
    while True:
        log(f"\ncycle {cycle_index}: {reason}")
        pool = _pool_for(split, options, max(ngrams), min(frequencies), pool_cache, log)
        configurations = grid(options, ngrams, frequencies, budgets)

        def progress(evaluation: Evaluation, index: int, total: int) -> None:
            if index == 1 or index % 10 == 0 or index == total:
                status = "ok" if evaluation.accepted else evaluation.reason
                saving = (
                    f"{evaluation.summary['full_saving_percent']:.2f}%"
                    if evaluation.accepted and evaluation.summary
                    else "-"
                )
                log(f"  [{index}/{total}] {evaluation.configuration.label}: {status} full-saving {saving}")

        evaluations = run_grid(split, options, pool, configurations, cycle=cycle_index, progress=progress)
        cycle_winner = best(evaluations)
        if cycle_winner is None:
            raise RuntimeError(
                f"cycle {cycle_index} produced no configuration that passed verification"
            )

        improvement = 0.0
        if best_so_far is not None and best_so_far.full_tokens:
            improvement = 100.0 * (best_so_far.full_tokens - cycle_winner.full_tokens) / best_so_far.full_tokens

        cycle = Cycle(
            index=cycle_index,
            enabled_flag=enabled_flag,
            reason=reason,
            options=options,
            evaluations=evaluations,
            winner=cycle_winner,
            improvement_percent=improvement,
        )
        cycles.append(cycle)

        if cycle_index == 0:
            baseline_winner = cycle_winner
            best_so_far = cycle_winner
            log(
                f"  cycle 0 winner: {cycle_winner.configuration.label} "
                f"full-saving {cycle_winner.summary['full_saving_percent']:.2f}%"
            )
        else:
            log(
                f"  cycle {cycle_index} winner: {cycle_winner.configuration.label} "
                f"full-saving {cycle_winner.summary['full_saving_percent']:.2f}% "
                f"({improvement:+.2f}% full cost vs best so far)"
            )
            if improvement < MIN_CYCLE_IMPROVEMENT_PERCENT:
                stale_cycles += 1
            else:
                stale_cycles = 0
            if cycle_winner.full_tokens < best_so_far.full_tokens:
                best_so_far = cycle_winner
            else:
                # A cycle that made things worse does not keep its flag.
                options = best_so_far.configuration.options
                if enabled_flag:
                    log(f"  reverting {enabled_flag}: it did not lower full cost")

        if stale_cycles >= NO_IMPROVEMENT_PATIENCE:
            stop_reason = (
                f"{NO_IMPROVEMENT_PATIENCE} consecutive cycles below "
                f"{MIN_CYCLE_IMPROVEMENT_PERCENT}% full-cost improvement"
            )
            break
        if cycle_index >= max_cycles:
            stop_reason = f"reached the {max_cycles}-cycle limit"
            break

        dictionary_winner = best(
            [item for item in evaluations if item.configuration.strategy == "learned_dictionary"]
        )
        enabled_flag, reason = choose_improvement(
            best_so_far, dictionary_winner, split, options, used_flags, pool
        )
        if enabled_flag is None:
            stop_reason = reason
            break
        used_flags.add(enabled_flag)
        options = options.with_flag(enabled_flag, True)
        cycle_index += 1

    winner = best_so_far or cycles[0].winner
    assert winner is not None
    winner_dictionary = _rebuild_dictionary(winner, split, pool_cache, ngrams, frequencies)

    # Final correctness gate on the selected winner, run again from scratch.
    final_check = verify_corpus(session_list(split.holdout), winner.configuration.options, winner_dictionary)
    if not final_check.ok:  # pragma: no cover - the grid already rejected these
        raise RuntimeError(f"selected winner failed final verification: {final_check.failures[0]}")

    log("\nre-testing the selected configuration on other splits")
    stability = stability_check(
        corpus, winner.configuration, STABILITY_SEEDS, train_ratio, ngrams, frequencies, log
    )
    overlap = dictionary_overlap(winner_dictionary)

    verdict, reasons = _verdict(winner)
    return OptimizationRun(
        stability=stability,
        dictionary_overlap=overlap,
        manifest=manifest,
        cycles=cycles,
        winner=winner,
        winner_dictionary=winner_dictionary,
        verdict=verdict,
        verdict_reasons=reasons,
        stop_reason=stop_reason,
        baseline=baseline_winner,
        elapsed_seconds=time.time() - started,
    )


def _pool_for(
    split: Split,
    options: ProtocolOptions,
    max_ngram: int,
    floor: int,
    cache: dict[str, CandidatePool],
    log: Callable[[str], None],
) -> CandidatePool:
    """Mine one candidate pool per distinct training encoding.

    Only the protocol flags change the training payload, so the expensive
    mining pass is shared by the whole grid within a cycle, and reused across
    cycles whose flags do not alter the encoding.
    """
    key = _encoding_key(options)
    if key in cache:
        return cache[key]
    lines = training_lines(split, options)
    started = time.time()
    pool = mine(lines, max_ngram=max_ngram, floor=floor)
    log(f"  mined {pool.size:,} candidate sequences from the training split in {time.time() - started:.1f}s")
    cache[key] = pool
    return pool


def _encoding_key(options: ProtocolOptions) -> str:
    return json.dumps({name: getattr(options, name) for name in _ENCODING_FLAGS}, sort_keys=True)


def _rebuild_dictionary(
    winner: Evaluation,
    split: Split,
    cache: dict[str, CandidatePool],
    ngrams: tuple[int, ...],
    frequencies: tuple[int, ...],
) -> Dictionary | None:
    configuration = winner.configuration
    if configuration.strategy != "learned_dictionary":
        return None
    key = _encoding_key(configuration.options)
    pool = cache.get(key)
    if pool is None:
        pool = mine(training_lines(split, configuration.options), max_ngram=max(ngrams), floor=min(frequencies))
        cache[key] = pool
    dictionary = pool.build(
        max_ngram=configuration.max_ngram,
        min_frequency=configuration.min_frequency,
        budget=configuration.vocabulary_budget,
    )
    if configuration.options.prune_unprofitable:
        from .benchmark import prune_dictionary

        dictionary = prune_dictionary(dictionary, split, configuration.options)
    return dictionary


#: Alternative split seeds the winner is re-tested on.  A configuration that
#: only wins on one split is not a result, it is an artefact of that split.
STABILITY_SEEDS: tuple[int, ...] = (11, 23, 47)


def stability_check(
    corpus: Corpus,
    configuration: Configuration,
    seeds: tuple[int, ...],
    train_ratio: float,
    ngrams: tuple[int, ...],
    frequencies: tuple[int, ...],
    log: Callable[[str], None],
) -> dict[str, Any]:
    """Re-run the selected configuration on other train / held-out splits."""
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        split = split_by_task(corpus, train_ratio=train_ratio, seed=seed)
        split.assert_disjoint()
        pool = None
        if configuration.strategy == "learned_dictionary":
            pool = mine(
                training_lines(split, configuration.options),
                max_ngram=max(ngrams),
                floor=min(frequencies),
            )
        evaluation = evaluate(configuration, split, pool)
        summary = evaluation.summary or {}
        rows.append(
            {
                "seed": seed,
                "accepted": evaluation.accepted,
                "lossless": bool(evaluation.verification.get("lossless")),
                "dictionary_size": evaluation.dictionary_size,
                "full_saving_percent": summary.get("full_saving_percent"),
                "median_break_even_handoffs": summary.get("median_break_even_handoffs"),
            }
        )
        log(
            f"  stability seed {seed}: "
            + (
                f"{summary.get('full_saving_percent', 0.0):.2f}% full saving"
                if evaluation.accepted
                else f"rejected ({evaluation.reason})"
            )
        )
    savings = [row["full_saving_percent"] for row in rows if row["full_saving_percent"] is not None]
    return {
        "seeds": list(seeds),
        "runs": rows,
        "all_lossless": all(row["lossless"] for row in rows),
        "min_full_saving_percent": min(savings) if savings else None,
        "max_full_saving_percent": max(savings) if savings else None,
        "spread_percentage_points": (max(savings) - min(savings)) if len(savings) > 1 else 0.0,
    }


def dictionary_overlap(dictionary: Dictionary | None, limit: int = 2_000) -> dict[str, Any]:
    """Count entries that duplicate or contain one another.

    Longest-match substitution already resolves overlaps at encode time, but a
    dictionary full of near-duplicate spans is paying bootstrap cost several
    times for the same text, which is worth surfacing.
    """
    if dictionary is None or not len(dictionary):
        return {"entries": 0, "distinct_texts": 0, "contained_in_another": 0, "measured": True}
    texts = [entry.text for entry in dictionary.entries]
    distinct = sorted(set(texts))
    if len(distinct) > limit:
        return {
            "entries": len(texts),
            "distinct_texts": len(distinct),
            "contained_in_another": None,
            "measured": False,
        }
    contained = sum(
        1 for text in distinct if any(text != other and text in other for other in distinct)
    )
    return {
        "entries": len(texts),
        "distinct_texts": len(distinct),
        "contained_in_another": contained,
        "measured": True,
    }


def _verdict(winner: Evaluation) -> tuple[str, list[str]]:
    summary = winner.summary or {}
    saving = float(summary.get("full_saving_percent", 0.0))
    break_even = summary.get("median_break_even_handoffs")
    reasons: list[str] = []

    saving_ok = saving >= PRACTICAL_SAVING_PERCENT
    reasons.append(
        f"full held-out token saving {saving:.2f}% "
        f"({'meets' if saving_ok else 'misses'} the {PRACTICAL_SAVING_PERCENT:.0f}% threshold)"
    )
    if break_even is None:
        break_even_ok = False
        reasons.append("median break-even is never reached inside a held-out session")
    else:
        break_even_ok = break_even <= PRACTICAL_BREAK_EVEN_HANDOFFS
        reasons.append(
            f"median break-even at {break_even:.1f} handoffs "
            f"({'meets' if break_even_ok else 'misses'} the "
            f"{PRACTICAL_BREAK_EVEN_HANDOFFS}-handoff threshold)"
        )
    return ("practical" if saving_ok and break_even_ok else "research-only"), reasons


def instructions_for(winner: Evaluation, dictionary: Dictionary | None) -> str:
    return reconstruction_instructions(winner.configuration.options, dictionary)


def configuration_from_json(payload: dict[str, Any]) -> Configuration:
    return Configuration(
        strategy=payload["strategy"],
        options=ProtocolOptions.from_json(payload.get("protocol", {})),
        max_ngram=int(payload.get("max_ngram", 0)),
        min_frequency=int(payload.get("min_frequency", 0)),
        vocabulary_budget=int(payload.get("vocabulary_budget", 0)),
    )
