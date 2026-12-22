"""Validate coverage, prompt identities and published downstream numbers on CPU."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from benchmarks.downstream_report import DEFAULT, compact, read_run, summarize, unpack
from benchmarks.numeric_answer import number, predict
from benchmarks.task_figure import figure


class PairedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = unpack((DEFAULT / "pairs.csv.gz").read_bytes())

    def test_tables(self):
        self.assertEqual(len(self.pairs), 32056)
        for name, table in summarize(self.pairs).items():
            self.assertEqual((DEFAULT / name).read_text(encoding="utf8"), table)

    def test_round_trip(self):
        self.assertEqual(unpack(compact(self.pairs)), self.pairs)

    def test_reject_overlap_or_incomplete_runs(self):
        for rows in (self.pairs[:-1], self.pairs + [self.pairs[0]]):
            with self.assertRaises(ValueError):
                summarize(rows)

    def test_strict_scores(self):
        for r in self.pairs:
            if r[0] == "gsm8k":
                for j in (4, 5):
                    self.assertLessEqual(r[j], r[j + 2])
                    self.assertLessEqual(r[j], r[j + 4])

    def test_figure(self):
        actual = sha256(figure().encode()).hexdigest()
        self.assertEqual(actual, "f5d47a2a84b2eb95419bfb8e43714f1f0017a7f7ab986b8cb33ea929582207fd")

    def test_input_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            for letter, mode in enumerate(("bf16", "w4a4")):
                row = {
                    "mode": mode,
                    "count": 1,
                    "items": [[0, str(letter) * 64, 1, 1, 1]],
                    "task": "gsm8k",
                    "shots": 4,
                    "batch": 16,
                }
                (base / f"{mode}-gsm8k.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Input mismatch"):
                read_run(base)


class AnswerExtraction(unittest.TestCase):
    def test_first_answer(self):
        strict, fallback = predict(
            "Worked answer 7. #### $1,234.50\nQuestion: Another 9?\nAnswer: #### 5"
        )
        self.assertEqual(number(strict), number("1234.5"))
        self.assertEqual(strict, fallback)

    def test_loose_only(self):
        strict, fallback = predict("Result: -42.00\nQ: 49?\nAnswer: #### 49")
        self.assertIsNone(strict)
        self.assertEqual(number(fallback), -42)
        self.assertIsNone(number(None))
        self.assertEqual(predict("no numbers"), (None, None))
