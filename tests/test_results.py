"""Tests on the recorded trials require only Python."""

import csv
import math
import unittest
from hashlib import sha256
from statistics import median

from benchmarks.report import DEFAULT, measurements, read, render, validated


class ResultsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recorded = measurements(DEFAULT)

    def test_checked_in_report(self):
        self.assertEqual(
            render(self.recorded), (DEFAULT / "REPORT.md").read_text(encoding="utf-8")
        )

    def test_forward(self):
        scores = read(DEFAULT, "summary.json")["scores"]
        with (DEFAULT / "rounds.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 66)
        for path in ("graph", "eager"):
            for stage in ("prefill", "decode"):
                for mode, v in self.recorded[path, stage].items():
                    times = [
                        float(r["tokens_per_second"])
                        for r in rows
                        if (r["path"], r["stage"], r["mode"]) == (path, stage, mode)
                    ]
                    self.assertAlmostEqual(v, median(times))
                    self.assertAlmostEqual(v, scores[path + "_" + stage][mode])

    def test_request(self):
        with (DEFAULT / "trials.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 24)
        for path in ("graph", "eager"):
            for mode, v in self.recorded[path, "request"].items():
                times = [
                    float(r["wall_ms"])
                    for r in rows
                    if (r["mode"], r["variant"]) == (path, mode)
                ]
                self.assertAlmostEqual(v, median(times) / 1000)
        v = self.recorded["graph", "request"]
        self.assertEqual(round(v["bf16"] / v["both"], 2), 1.33)

    def test_reject_partial_or_invalid_runs(self):
        for seq in ([1, 2], [1, 2, math.nan], [0, 2, 3]):
            with self.assertRaises(ValueError):
                validated(seq, 3)

    def test_fusion(self):
        v = self.recorded["projections", "decode"]
        self.assertAlmostEqual(v["split"] / v["opt"], 2.15, places=2)

    def test_figure(self):
        from benchmarks.figure import figure

        actual = sha256(figure().encode()).hexdigest()
        self.assertEqual(actual, "d6f13cc18a3f76bb6d122085b6304b47effedad0b8f15a5752d659a926dd5c9a")

    def test_group_sweep(self):
        for key in ("32", "128", "row"):
            r = read(DEFAULT.parent / "group-size", f"step9_w4a4_{key}.json")
            self.assertEqual(key, r["group"])
            self.assertAlmostEqual(r["prefill_tok_per_s"] * r["prefill_ms"] / 1000, 2048)
            for dataset in ("wikitext2", "c4"):
                self.assertGreater(r[dataset + "_ppl"], 1)
