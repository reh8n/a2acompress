"""End-to-end CLI pipeline: normalize -> train -> encode -> decode -> verify."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from a2acompress.canonical import canonical_json
from a2acompress.cli import main

FIXTURES = Path(__file__).parent / "fixtures" / "adversarial_records.jsonl"


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)

    def tearDown(self):
        self._directory.cleanup()

    def test_full_pipeline_is_lossless(self):
        records = self.root / "records.jsonl"
        dictionary = self.root / "dictionary.json"
        payload = self.root / "payload.txt"
        restored = self.root / "restored.jsonl"

        self.assertEqual(
            main(["normalize", "--adapter", "synthetic", "--limit", "12", "--output", str(records)]), 0
        )
        self.assertEqual(
            main(
                [
                    "train",
                    "--records", str(records),
                    "--output", str(dictionary),
                    "--max-ngram", "6",
                    "--min-frequency", "2",
                    "--budget", "150",
                    "--ngrams", "6",
                    "--frequencies", "2",
                ]
            ),
            0,
        )
        entries = json.loads(dictionary.read_text(encoding="utf-8"))
        self.assertGreater(entries["size"], 0)

        self.assertEqual(
            main(["encode", "--records", str(records), "--dictionary", str(dictionary),
                  "--output", str(payload)]), 0
        )
        self.assertEqual(
            main(["decode", "--payload", str(payload), "--dictionary", str(dictionary),
                  "--output", str(restored)]), 0
        )
        self.assertEqual(main(["verify", "--records", str(records),
                               "--dictionary", str(dictionary)]), 0)

        original = [json.loads(line) for line in records.read_text(encoding="utf-8").splitlines() if line]
        recovered = [json.loads(line) for line in restored.read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(
            [canonical_json(record) for record in original],
            [canonical_json(record) for record in recovered],
        )

    def test_verify_passes_on_the_committed_fixtures(self):
        self.assertEqual(main(["verify", "--records", str(FIXTURES)]), 0)

    def test_optimize_writes_a_complete_release_folder(self):
        release = self.root / "release"
        self.assertEqual(
            main(
                [
                    "optimize",
                    "--adapter", "synthetic",
                    "--limit", "16",
                    "--ngrams", "4",
                    "--frequencies", "2",
                    "--budgets", "0,100",
                    "--max-cycles", "2",
                    "--output", str(release),
                ]
            ),
            0,
        )
        for name in ("README.md", "optimization_report.md", "optimization_results.json",
                     "best_protocol.json", "best_dictionary.json", "run_manifest.json"):
            self.assertTrue((release / name).is_file(), name)
        self.assertTrue(list((release / "charts").glob("*.png")))

        import subprocess
        import sys

        checker = Path(__file__).resolve().parents[1] / "scripts" / "check_release.py"
        completed = subprocess.run(
            [sys.executable, str(checker), str(release)], capture_output=True, text=True
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_readme_states_the_custom_token_limitation(self):
        readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
        self.assertIn("cannot", readme)
        self.assertIn("custom token IDs", readme)


if __name__ == "__main__":
    unittest.main()
