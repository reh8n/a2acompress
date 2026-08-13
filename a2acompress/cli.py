"""Command line interface.

    a2acompress fetch      download a bounded public dataset sample (git-ignored)
    a2acompress normalize  source corpus  -> canonical A2A records
    a2acompress train      canonical records -> learned sequence dictionary
    a2acompress encode     canonical records -> compact payload
    a2acompress decode     compact payload   -> canonical records
    a2acompress verify     prove the round trip is lossless
    a2acompress benchmark  one held-out evaluation of the full search grid
    a2acompress optimize   the bounded build/test/improve loop + release folder
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from . import __version__, tokens
from .benchmark import (
    MIN_FREQUENCIES,
    NGRAM_LENGTHS,
    VOCABULARY_BUDGETS,
    best,
    grid,
    run_grid,
    training_lines,
)
from .canonical import canonical_json, group_by_task
from .corpus import Corpus, describe, load_corpus, session_list, split_by_task, write_jsonl
from .dictionary import Dictionary, mine
from .protocol import (
    ProtocolOptions,
    decode_session,
    encode_session,
    reconstruction_instructions,
)
from .verify import verify_corpus


def _positive_ints(value: str) -> tuple[int, ...]:
    parts = tuple(sorted({int(item) for item in value.split(",") if item.strip()}))
    if not parts or any(number < 0 for number in parts):
        raise argparse.ArgumentTypeError("expected a comma-separated list of non-negative integers")
    return parts


def _read_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _protocol_from_args(args: argparse.Namespace) -> ProtocolOptions:
    if getattr(args, "protocol", None):
        payload = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
        return ProtocolOptions.from_json(payload.get("protocol", payload))
    return ProtocolOptions()


def _dictionary_from_args(args: argparse.Namespace) -> Dictionary | None:
    path = getattr(args, "dictionary", None)
    if not path:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    dictionary = Dictionary.from_json(payload)
    return dictionary if len(dictionary) else None


# --------------------------------------------------------------- subcommands


def command_fetch(args: argparse.Namespace) -> int:
    from .fetch import fetch_toolbench

    if args.dataset != "toolbench":
        print(f"unknown dataset {args.dataset!r}", file=sys.stderr)
        return 2
    result = fetch_toolbench(args.output, limit=args.limit)
    failed = result.pop("failed", [])
    print(json.dumps(result, indent=2))
    if failed:
        print(f"{len(failed)} file(s) failed; first: {failed[0]}", file=sys.stderr)
    return 0


def command_normalize(args: argparse.Namespace) -> int:
    corpus = load_corpus(args.adapter, source=args.source, limit=args.limit, seed=args.seed)
    write_jsonl(corpus.records, args.output)
    print(json.dumps(describe(corpus), indent=2))
    print(f"wrote {len(corpus.records):,} canonical records to {args.output}")
    return 0


def command_train(args: argparse.Namespace) -> int:
    corpus = Corpus(name=str(args.records), sessions=group_by_task(_read_records(args.records)))
    split = split_by_task(corpus, train_ratio=args.train_ratio, seed=args.seed)
    split.assert_disjoint()
    options = _protocol_from_args(args)
    lines = training_lines(split, options)
    pool = mine(lines, max_ngram=max(args.ngrams), floor=min(args.frequencies))
    dictionary = pool.build(
        max_ngram=args.max_ngram, min_frequency=args.min_frequency, budget=args.budget
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(dictionary.to_json(), indent=2) + "\n", encoding="utf-8")
    print(
        f"mined {pool.size:,} candidates from {len(split.train.sessions):,} training tasks; "
        f"selected {len(dictionary):,} entries -> {args.output}"
    )
    print(f"held-out tasks excluded from training: {len(split.holdout.sessions):,}")
    return 0


def command_encode(args: argparse.Namespace) -> int:
    records = _read_records(args.records)
    sessions = group_by_task(records)
    options = _protocol_from_args(args)
    dictionary = _dictionary_from_args(args)

    payloads: list[str] = []
    for task in sorted(sessions):
        encoded = encode_session(sessions[task], options, dictionary)
        block = encoded.bootstrap + "\n" + encoded.payload if encoded.bootstrap else encoded.payload
        payloads.append(block)
    output = "\n\n".join(payloads)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(output, encoding="utf-8")
        print(f"wrote {len(sessions)} session payload(s) to {args.output}")
    else:
        print(output)

    raw = "\n".join(canonical_json(record) for record in records)
    instructions = reconstruction_instructions(options, dictionary)
    print(
        f"raw {tokens.count(raw):,} tokens | payload {tokens.count(output):,} | "
        f"instructions {tokens.count(instructions):,}",
        file=sys.stderr,
    )
    return 0


def command_decode(args: argparse.Namespace) -> int:
    options = _protocol_from_args(args)
    dictionary = _dictionary_from_args(args)
    text = Path(args.payload).read_text(encoding="utf-8")
    records: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        block = block.strip("\n")
        if not block:
            continue
        lines = block.split("\n")
        # A leading D block belongs to the dictionary, not the payload.
        while lines and not lines[0].startswith("#"):
            lines.pop(0)
        records.extend(decode_session("\n".join(lines), options, dictionary))
    if args.output:
        write_jsonl(records, args.output)
        print(f"wrote {len(records):,} canonical records to {args.output}")
    else:
        for record in records:
            print(canonical_json(record))
    return 0


def command_verify(args: argparse.Namespace) -> int:
    records = _read_records(args.records)
    sessions = session_list(Corpus(name="verify", sessions=group_by_task(records)))
    options = _protocol_from_args(args)
    dictionary = _dictionary_from_args(args)
    result = verify_corpus(sessions, options, dictionary, stop_after=args.max_failures)
    print(json.dumps(result.to_json(), indent=2))
    if result.ok:
        print(f"lossless: {result.records:,} records in {result.sessions:,} sessions round-tripped exactly")
        return 0
    print(f"NOT lossless: {len(result.failures)} failure(s)", file=sys.stderr)
    return 1


def command_benchmark(args: argparse.Namespace) -> int:
    corpus = load_corpus(args.adapter, source=args.source, limit=args.limit, seed=args.seed)
    split = split_by_task(corpus, train_ratio=args.train_ratio, seed=args.seed)
    split.assert_disjoint()
    options = _protocol_from_args(args)
    pool = mine(training_lines(split, options), max_ngram=max(args.ngrams), floor=min(args.frequencies))
    configurations = grid(options, args.ngrams, args.frequencies, args.budgets)
    evaluations = run_grid(split, options, pool, configurations)
    winner = best(evaluations)
    payload = {
        "corpus": describe(corpus),
        "train": describe(split.train),
        "holdout": describe(split.holdout),
        "evaluated": len(evaluations),
        "accepted": sum(1 for item in evaluations if item.accepted),
        "winner": winner.to_json() if winner else None,
        "evaluations": [item.to_json() for item in evaluations],
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.output}")
    if winner is None:
        print("no configuration passed verification", file=sys.stderr)
        return 1
    summary = winner.summary or {}
    print(
        f"winner {winner.configuration.label}: full cost {summary['full_tokens']:,} vs raw "
        f"{summary['raw_tokens']:,} ({summary['full_saving_percent']:.2f}% saved)"
    )
    return 0


def command_optimize(args: argparse.Namespace) -> int:
    from .optimize import optimize
    from .reporting import write_release

    def log(message: str) -> None:
        # Unbuffered so a long run is watchable in CI logs and terminals.
        print(message, flush=True)

    corpus = load_corpus(args.adapter, source=args.source, limit=args.limit, seed=args.seed)
    run = optimize(
        corpus,
        log=log,
        seed=args.seed,
        train_ratio=args.train_ratio,
        adapter=args.adapter,
        source=args.source,
        limit=args.limit,
        ngrams=args.ngrams,
        frequencies=args.frequencies,
        budgets=args.budgets,
        max_cycles=args.max_cycles,
    )
    written = write_release(run, args.output, charts=not args.no_charts)
    summary = run.winner.summary or {}
    print("")
    print(f"verdict: {run.verdict}")
    for reason in run.verdict_reasons:
        print(f"  - {reason}")
    print(f"selected: {run.winner.configuration.label}")
    print(
        f"held-out full cost {summary['full_tokens']:,} vs raw {summary['raw_tokens']:,} "
        f"({summary['full_saving_percent']:.2f}% saved)"
    )
    print(f"stopped: {run.stop_reason}")
    for path in written:
        print(f"  wrote {path}")
    return 0


# ------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="a2acompress", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"a2acompress {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_corpus_arguments(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--adapter", default="synthetic", choices=["toolbench", "jsonl", "synthetic"])
        sub.add_argument("--source", type=Path, help="dataset directory or file (not needed for synthetic)")
        sub.add_argument("--limit", type=int, help="maximum number of tasks to load")
        sub.add_argument("--seed", type=int, default=7)
        sub.add_argument("--train-ratio", type=float, default=0.8)

    def add_grid_arguments(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--ngrams", type=_positive_ints, default=NGRAM_LENGTHS)
        sub.add_argument("--frequencies", type=_positive_ints, default=MIN_FREQUENCIES)
        sub.add_argument("--budgets", type=_positive_ints, default=VOCABULARY_BUDGETS)

    fetch = subparsers.add_parser("fetch", help="download a bounded public dataset sample")
    fetch.add_argument("--dataset", default="toolbench")
    fetch.add_argument("--output", type=Path, default=Path("data/toolbench"))
    fetch.add_argument("--limit", type=int, default=240)
    fetch.set_defaults(handler=command_fetch)

    normalize = subparsers.add_parser("normalize", help="source corpus -> canonical A2A records")
    add_corpus_arguments(normalize)
    normalize.add_argument("--output", type=Path, required=True)
    normalize.set_defaults(handler=command_normalize)

    train = subparsers.add_parser("train", help="learn a sequence dictionary on the training split")
    train.add_argument("--records", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--protocol", type=Path, help="best_protocol.json to reuse its flags")
    train.add_argument("--max-ngram", type=int, default=8)
    train.add_argument("--min-frequency", type=int, default=3)
    train.add_argument("--budget", type=int, default=500)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--train-ratio", type=float, default=0.8)
    add_grid_arguments(train)
    train.set_defaults(handler=command_train)

    encode = subparsers.add_parser("encode", help="canonical records -> compact payload")
    encode.add_argument("--records", type=Path, required=True)
    encode.add_argument("--output", type=Path)
    encode.add_argument("--protocol", type=Path)
    encode.add_argument("--dictionary", type=Path)
    encode.set_defaults(handler=command_encode)

    decode = subparsers.add_parser("decode", help="compact payload -> canonical records")
    decode.add_argument("--payload", type=Path, required=True)
    decode.add_argument("--output", type=Path)
    decode.add_argument("--protocol", type=Path)
    decode.add_argument("--dictionary", type=Path)
    decode.set_defaults(handler=command_decode)

    verify = subparsers.add_parser("verify", help="prove the round trip is lossless")
    verify.add_argument("--records", type=Path, required=True)
    verify.add_argument("--protocol", type=Path)
    verify.add_argument("--dictionary", type=Path)
    verify.add_argument("--max-failures", type=int, default=5)
    verify.set_defaults(handler=command_verify)

    benchmark = subparsers.add_parser("benchmark", help="one held-out evaluation of the search grid")
    add_corpus_arguments(benchmark)
    add_grid_arguments(benchmark)
    benchmark.add_argument("--protocol", type=Path)
    benchmark.add_argument("--output", type=Path)
    benchmark.set_defaults(handler=command_benchmark)

    optimize = subparsers.add_parser("optimize", help="the bounded build/test/improve loop")
    add_corpus_arguments(optimize)
    add_grid_arguments(optimize)
    optimize.add_argument("--output", type=Path, default=Path("release"))
    optimize.add_argument("--max-cycles", type=int, default=10)
    optimize.add_argument("--no-charts", action="store_true")
    optimize.set_defaults(handler=command_optimize)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
