"""Acceptance tests for honest accounting and the bounded loop."""

from __future__ import annotations

import unittest

from a2acompress import tokens
from a2acompress.adapters import synthetic
from a2acompress.benchmark import evaluate, grid, run_grid, training_lines
from a2acompress.canonical import canonical_json, group_by_task
from a2acompress.corpus import Corpus, load_corpus, session_list, split_by_task
from a2acompress.costs import instruction_cost, score_session, summarise
from a2acompress.dictionary import mine
from a2acompress.optimize import optimize
from a2acompress.protocol import ProtocolOptions, encode_session


def small_corpus(count: int = 16, seed: int = 3) -> Corpus:
    return Corpus(name="synthetic", sessions=group_by_task(synthetic.load(count=count, seed=seed)))


class SplitTests(unittest.TestCase):
    def test_split_is_by_complete_task(self):
        corpus = small_corpus(20)
        split = split_by_task(corpus, train_ratio=0.8, seed=7)
        self.assertEqual(set(split.train.sessions) & set(split.holdout.sessions), set())
        self.assertEqual(
            len(split.train.sessions) + len(split.holdout.sessions), len(corpus.sessions)
        )
        for task in split.holdout.sessions:
            self.assertNotIn(task, split.train.sessions)

    def test_split_is_deterministic_for_a_seed(self):
        corpus = small_corpus(20)
        first = split_by_task(corpus, seed=7)
        second = split_by_task(corpus, seed=7)
        other = split_by_task(corpus, seed=8)
        self.assertEqual(sorted(first.holdout.sessions), sorted(second.holdout.sessions))
        self.assertNotEqual(sorted(first.holdout.sessions), sorted(other.holdout.sessions))

    def test_holdout_text_never_reaches_dictionary_training(self):
        corpus = small_corpus(20)
        split = split_by_task(corpus, seed=7)
        options = ProtocolOptions()
        lines = training_lines(split, options)
        joined = "\n".join(lines)
        for task in split.holdout.sessions:
            self.assertNotIn(f"#{task}|", joined)

        pool = mine(lines, max_ngram=8, floor=2)
        dictionary = pool.build(max_ngram=8, min_frequency=2, budget=200)
        for task in split.holdout.sessions:
            for entry in dictionary.entries:
                self.assertNotIn(task, entry.text)


class AccountingTests(unittest.TestCase):
    def setUp(self):
        self.corpus = small_corpus(16)
        self.split = split_by_task(self.corpus, seed=7)
        self.options = ProtocolOptions()

    def test_full_cost_includes_instructions_and_bootstrap(self):
        pool = mine(training_lines(self.split, self.options), max_ngram=8, floor=2)
        dictionary = pool.build(max_ngram=8, min_frequency=2, budget=200)
        instructions = instruction_cost(self.options, dictionary)
        self.assertGreater(instructions, 0)

        costs = []
        for records in session_list(self.split.holdout):
            costs.append(score_session(records, self.options, dictionary, instructions))
        summary = summarise(costs)
        self.assertEqual(
            summary.full_tokens,
            summary.payload_tokens + summary.bootstrap_tokens + summary.instruction_tokens,
        )
        self.assertGreater(summary.bootstrap_tokens, 0)
        self.assertLess(summary.full_saving_percent, summary.payload_only_saving_percent)

    def test_raw_baseline_is_actual_cl100k_of_canonical_json(self):
        records = session_list(self.split.holdout)[0]
        expected = tokens.count("\n".join(canonical_json(record) for record in records))
        cost = score_session(records, self.options, None, 0)
        self.assertEqual(cost.raw_tokens, expected)

    def test_transport_size_is_separate_from_tokens(self):
        records = session_list(self.split.holdout)[0]
        cost = score_session(records, self.options, None, 0)
        self.assertGreater(cost.raw_gzip_bytes, 0)
        self.assertNotEqual(cost.raw_gzip_bytes, cost.raw_tokens)

    def test_minimal_instructions_cut_overhead_and_stay_complete(self):
        from a2acompress.protocol import (
            encode_session,
            reconstruction_instructions,
            session_features,
        )

        records = session_list(self.split.holdout)[0]
        full_options = self.options
        terse_options = self.options.with_flag("minimal_instructions")

        full = instruction_cost(full_options, None)
        terse = instruction_cost(terse_options, None)
        self.assertLess(terse, full)

        # Session-filtered instructions never drop a line for a feature the
        # session actually uses: every kind present must still be documented.
        encoded = encode_session(records, terse_options, None)
        features = session_features(records, encoded)
        text = reconstruction_instructions(terse_options, None, features)
        for kind in features["kinds"]:
            self.assertIn(kind, text)
        self.assertLessEqual(instruction_cost(terse_options, None, features), terse)

    def test_adaptive_instruction_costs_flow_into_the_summary(self):
        from a2acompress.benchmark import evaluate, grid

        options = self.options.with_flag("minimal_instructions")
        configuration = grid(options, (4,), (2,), (0,))[0]
        evaluation = evaluate(configuration, self.split, None)
        self.assertTrue(evaluation.accepted)
        summary = evaluation.summary
        self.assertEqual(
            summary["full_tokens"],
            summary["payload_tokens"] + summary["bootstrap_tokens"] + summary["instruction_tokens"],
        )
        baseline = evaluate(grid(self.options, (4,), (2,), (0,))[0], self.split, None)
        self.assertLess(summary["instruction_tokens"], baseline.summary["instruction_tokens"])

    def test_eager_bootstrap_delays_break_even_more_than_lazy(self):
        pool = mine(training_lines(self.split, self.options), max_ngram=8, floor=2)
        dictionary = pool.build(max_ngram=8, min_frequency=2, budget=500)
        records = session_list(self.split.holdout)[0]

        eager = ProtocolOptions(lazy_bootstrap=False)
        lazy = ProtocolOptions(lazy_bootstrap=True)
        eager_cost = score_session(records, eager, dictionary, instruction_cost(eager, dictionary))
        lazy_cost = score_session(records, lazy, dictionary, instruction_cost(lazy, dictionary))
        self.assertLessEqual(lazy_cost.bootstrap_tokens, eager_cost.bootstrap_tokens)


class BenchmarkTests(unittest.TestCase):
    def test_every_accepted_configuration_is_lossless(self):
        corpus = small_corpus(14)
        split = split_by_task(corpus, seed=7)
        options = ProtocolOptions()
        pool = mine(training_lines(split, options), max_ngram=6, floor=2)
        evaluations = run_grid(split, options, pool, grid(options, (6,), (2,), (0, 100)))
        self.assertTrue(evaluations)
        for evaluation in evaluations:
            if evaluation.accepted:
                self.assertTrue(evaluation.verification["lossless"], evaluation.configuration.label)

    def test_fixed_schema_needs_no_dictionary(self):
        corpus = small_corpus(10)
        split = split_by_task(corpus, seed=7)
        options = ProtocolOptions()
        configuration = grid(options, (4,), (2,), (0,))[0]
        evaluation = evaluate(configuration, split, None)
        self.assertTrue(evaluation.accepted)
        self.assertEqual(evaluation.dictionary_size, 0)


class OptimizeLoopTests(unittest.TestCase):
    def test_loop_terminates_with_one_winner_and_a_verdict(self):
        corpus = small_corpus(14, seed=4)
        run = optimize(
            corpus,
            seed=7,
            adapter="synthetic",
            ngrams=(6,),
            frequencies=(2,),
            budgets=(0, 100),
            max_cycles=3,
            log=lambda _message: None,
        )
        self.assertIn(run.verdict, {"practical", "research-only"})
        self.assertTrue(run.verdict_reasons)
        self.assertTrue(run.stop_reason)
        self.assertIsNotNone(run.winner.summary)
        self.assertTrue(run.winner.verification["lossless"])
        self.assertLessEqual(len(run.cycles), 4)

    def test_the_winner_is_re_tested_on_other_splits(self):
        corpus = small_corpus(14, seed=4)
        run = optimize(
            corpus,
            seed=7,
            adapter="synthetic",
            ngrams=(6,),
            frequencies=(2,),
            budgets=(0, 100),
            max_cycles=1,
            log=lambda _message: None,
        )
        runs = run.stability["runs"]
        self.assertTrue(runs)
        self.assertNotIn(7, [row["seed"] for row in runs])
        for row in runs:
            if row["accepted"]:
                self.assertTrue(row["lossless"], row["seed"])

    def test_manifest_records_everything_needed_to_reproduce(self):
        corpus = small_corpus(12, seed=6)
        run = optimize(
            corpus,
            seed=7,
            adapter="synthetic",
            ngrams=(4,),
            frequencies=(2,),
            budgets=(0, 100),
            max_cycles=1,
            log=lambda _message: None,
        )
        manifest = run.manifest
        for key in ("seed", "adapter", "train_ratio", "corpus_fingerprint", "search_space", "encoding"):
            self.assertIn(key, manifest)
        self.assertEqual(manifest["encoding"], "cl100k_base")
        self.assertEqual(manifest["corpus_fingerprint"], corpus.fingerprint())

    def test_same_seed_reproduces_the_same_winner(self):
        corpus = small_corpus(12, seed=6)
        first = optimize(corpus, seed=7, adapter="synthetic", ngrams=(4,), frequencies=(2,),
                         budgets=(0, 100), max_cycles=1, log=lambda _m: None)
        second = optimize(corpus, seed=7, adapter="synthetic", ngrams=(4,), frequencies=(2,),
                          budgets=(0, 100), max_cycles=1, log=lambda _m: None)
        self.assertEqual(first.winner.configuration.label, second.winner.configuration.label)
        self.assertEqual(first.winner.full_tokens, second.winner.full_tokens)
        self.assertEqual(first.verdict, second.verdict)


class AdapterTests(unittest.TestCase):
    def test_synthetic_corpus_covers_every_handoff_kind(self):
        corpus = small_corpus(30)
        kinds = {record["kind"] for record in corpus.records}
        self.assertEqual(
            kinds,
            {"plan", "message", "tool_call", "tool_result", "status", "artifact", "review",
             "error", "final"},
        )

    def test_jsonl_adapter_accepts_loose_transcripts(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transcript.jsonl"
            path.write_text(
                "\n".join(
                    json.dumps(item)
                    for item in [
                        {"session": "s1", "role": "planner", "content": "do the thing"},
                        {"session": "s1", "role": "builder", "content": "doing the thing"},
                        {"session": "s2", "role": "planner", "content": "do another thing"},
                        {"session": "s2", "role": "builder", "content": "done"},
                    ]
                ),
                encoding="utf-8",
            )
            corpus = load_corpus("jsonl", source=path)
            self.assertEqual(sorted(corpus.sessions), ["s1", "s2"])
            options = ProtocolOptions()
            for records in session_list(corpus):
                encoded = encode_session(records, options, None)
                self.assertTrue(encoded.payload.startswith("#"))


if __name__ == "__main__":
    unittest.main()
