"""Round-trip correctness: the property the whole project rests on."""

from __future__ import annotations

import itertools
import json
import unittest
from pathlib import Path

from a2acompress.adapters import synthetic
from a2acompress.canonical import canonical_json, canonicalize, group_by_task, renumber
from a2acompress.dictionary import Dictionary, Entry, mine
from a2acompress.protocol import (
    ProtocolOptions,
    ProtocolError,
    decode_session,
    encode_session,
)

FIXTURES = Path(__file__).parent / "fixtures" / "adversarial_records.jsonl"

FLAG_MATRIX = [
    ProtocolOptions(),
    ProtocolOptions(value_refs=False),
    ProtocolOptions(positional_body=True),
    ProtocolOptions(packed_header=True),
    ProtocolOptions(positional_body=True, packed_header=True),
    ProtocolOptions(positional_body=True, packed_header=True, lazy_bootstrap=True),
    ProtocolOptions(short_keys=False),
    ProtocolOptions(omit_defaults=False),
    ProtocolOptions(implicit_ids=False),
    ProtocolOptions(min_ref_chars=1),
    ProtocolOptions(aggressive_refs=True),
    ProtocolOptions(aggressive_refs=True, positional_body=True, packed_header=True),
    ProtocolOptions(minimal_instructions=True, positional_body=True, packed_header=True),
    ProtocolOptions(
        short_keys=False, omit_defaults=False, implicit_ids=False, value_refs=False
    ),
]


def load_fixture_sessions() -> list[list[dict]]:
    records = [json.loads(line) for line in FIXTURES.read_text(encoding="utf-8").splitlines() if line.strip()]
    sessions = group_by_task([canonicalize(record) for record in records])
    return [sessions[task] for task in sorted(sessions)]


class RoundTripTests(unittest.TestCase):
    def assert_round_trip(self, records, options, dictionary=None):
        encoded = encode_session(records, options, dictionary)
        decoded = decode_session(encoded.payload, options, dictionary)
        self.assertEqual(
            [canonical_json(record) for record in records],
            [canonical_json(record) for record in decoded],
            msg=f"round trip lost data with {options}",
        )

    def test_synthetic_corpus_round_trips_under_every_flag_combination(self):
        sessions = group_by_task(synthetic.load(count=8, seed=11))
        for options in FLAG_MATRIX:
            for task in sorted(sessions):
                with self.subTest(options=options, task=task):
                    self.assert_round_trip(sessions[task], options)

    def test_adversarial_fixtures_round_trip(self):
        for options in FLAG_MATRIX:
            for records in load_fixture_sessions():
                with self.subTest(options=options, task=records[0]["task"]):
                    self.assert_round_trip(records, options)

    def test_round_trip_with_a_learned_dictionary(self):
        sessions = group_by_task(synthetic.load(count=12, seed=5))
        tasks = sorted(sessions)
        train, holdout = tasks[:9], tasks[9:]
        options = ProtocolOptions()
        lines: list[str] = []
        for task in train:
            lines.extend(encode_session(sessions[task], options, None).payload.split("\n"))
        pool = mine(lines, max_ngram=8, floor=2)
        for budget in (100, 500):
            dictionary = pool.build(max_ngram=8, min_frequency=2, budget=budget)
            self.assertGreater(len(dictionary), 0)
            for task in holdout:
                with self.subTest(budget=budget, task=task):
                    self.assert_round_trip(sessions[task], options, dictionary)

    def test_payload_is_smaller_than_canonical_json(self):
        sessions = group_by_task(synthetic.load(count=4, seed=2))
        for task, records in sessions.items():
            raw = "\n".join(canonical_json(record) for record in records)
            payload = encode_session(records, ProtocolOptions(), None).payload
            self.assertLess(len(payload), len(raw), msg=task)


class EdgeCaseTests(unittest.TestCase):
    def _session(self, body_text: str) -> list[dict]:
        return renumber(
            [
                {"task": "edge", "kind": "message", "from": "a", "to": "b", "body": {"text": body_text}},
                {"task": "edge", "kind": "message", "from": "b", "to": "a", "body": {"text": body_text}},
            ]
        )

    def test_separator_characters_survive(self):
        for text in ["a|b", "a;b", "a\\b", "a\nb", "a\rb", "a,b", "a^b", "$0", "$$0", "~0", "~~", "#x", "="]:
            with self.subTest(text=text):
                for options in (ProtocolOptions(), ProtocolOptions(positional_body=True, min_ref_chars=1)):
                    records = self._session(text)
                    encoded = encode_session(records, options, None)
                    decoded = decode_session(encoded.payload, options, None)
                    self.assertEqual(decoded[0]["body"]["text"], text)
                    self.assertEqual(decoded[1]["body"]["text"], text)

    def test_value_reference_reuses_a_repeated_long_value(self):
        long_text = "the same long tool output repeated verbatim across two handoffs"
        records = self._session(long_text)
        with_refs = encode_session(records, ProtocolOptions(value_refs=True), None).payload
        without_refs = encode_session(records, ProtocolOptions(value_refs=False), None).payload
        self.assertLess(len(with_refs), len(without_refs))
        self.assertIn("$0", with_refs)

    def test_empty_parent_is_distinguishable_from_the_default(self):
        records = [
            canonicalize({"task": "t", "seq": 0, "kind": "message", "from": "a", "to": "b",
                          "id": "m0", "parent": "", "body": {"text": "one"}}),
            canonicalize({"task": "t", "seq": 1, "kind": "message", "from": "a", "to": "b",
                          "id": "m1", "parent": "", "body": {"text": "two"}}),
        ]
        options = ProtocolOptions()
        decoded = decode_session(encode_session(records, options, None).payload, options, None)
        self.assertEqual(decoded[1]["parent"], "")

    def test_extra_body_fields_survive_without_colliding_with_short_keys(self):
        records = renumber(
            [
                {
                    "task": "t",
                    "kind": "message",
                    "from": "a",
                    "to": "b",
                    "body": {"text": "hello", "t": {"nested": [1, 2]}, "cost": 3.5},
                }
            ]
        )
        options = ProtocolOptions()
        decoded = decode_session(encode_session(records, options, None).payload, options, None)
        self.assertEqual(decoded[0]["body"]["text"], "hello")
        self.assertEqual(decoded[0]["body"]["t"], {"nested": [1, 2]})
        self.assertEqual(decoded[0]["body"]["cost"], 3.5)

    def test_decoding_a_truncated_payload_raises(self):
        with self.assertRaises(ProtocolError):
            decode_session("no header here", ProtocolOptions(), None)

    def test_dictionary_placeholder_is_not_confused_with_literal_prefix(self):
        dictionary = Dictionary(entries=[Entry(text="repeated span of text", train_frequency=9, token_length=4)])
        for text in ["repeated span of text", "~repeated span of text~", "~~", "a ~ b"]:
            with self.subTest(text=text):
                substituted, _uses = dictionary.apply(text)
                self.assertEqual(dictionary.reverse(substituted), text)


class DeterminismTests(unittest.TestCase):
    def test_encoding_is_byte_stable(self):
        sessions = group_by_task(synthetic.load(count=3, seed=1))
        for options in FLAG_MATRIX[:4]:
            for records in sessions.values():
                first = encode_session(records, options, None).payload
                second = encode_session(records, options, None).payload
                self.assertEqual(first, second)

    def test_field_order_does_not_depend_on_input_key_order(self):
        base = {"task": "t", "seq": 0, "kind": "tool_call", "from": "a", "to": "b",
                "body": {"tool": "grep", "args": {"b": 1, "a": 2}, "call_id": "c1"}}
        shuffled = {"body": {"call_id": "c1", "args": {"a": 2, "b": 1}, "tool": "grep"},
                    "to": "b", "from": "a", "kind": "tool_call", "seq": 0, "task": "t"}
        options = ProtocolOptions()
        left = encode_session([canonicalize(base)], options, None).payload
        right = encode_session([canonicalize(shuffled)], options, None).payload
        self.assertEqual(left, right)


if __name__ == "__main__":
    unittest.main()
