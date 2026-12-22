"""CPU checks for four-way matched downstream evaluation."""

import csv
import json
import unittest
from hashlib import sha256
from statistics import mean

from benchmarks.ablation_figure import figure
from benchmarks.ablation_report import (
    DEST,
    FOUR,
    HEAD,
    SINGLE_COLS,
    match,
    output_row,
    stats,
    tables,
)
from benchmarks.downstream_report import DEFAULT, unpack


class AttributionArithmetic(unittest.TestCase):
    def test_weight_and_activation_labels(self):
        rows = [[(1, 1, 0, 0)], [(1, 1, 0, 0)], [(1, 0, 1, 0)], [(1, 1, 1, 1)]]
        row = dict(zip(HEAD, output_row("task", "acc", stats(rows))))
        self.assertEqual(float(row["weight_loss_pp"]), 25.0)
        self.assertEqual(float(row["activation_loss_pp"]), 50.0)
        self.assertEqual(float(row["w4a16_minus_w16a4_pp"]), 25.0)
        self.assertEqual(float(row["joint_minus_sum_pp"]), 0.0)
        self.assertEqual(row["w4a16_only"], 2)
        self.assertEqual(row["w16a4_only"], 1)

    def test_nonadditivity(self):
        rows = [[(1, 1, 1, 0)], [(1, 1, 1, 1)]]
        row = dict(zip(HEAD, output_row("task", "acc", stats(rows))))
        self.assertEqual(float(row["joint_minus_sum_pp"]), 50.0)
        self.assertEqual(float(row["gap_low95_pp"]), 0.0)
        self.assertEqual(float(row["gap_high95_pp"]), 0.0)


class FourWay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = unpack((DEFAULT / "pairs.csv.gz").read_bytes())
        cls.single = unpack((DEST / "pairs.csv.gz").read_bytes(), SINGLE_COLS)

    def test_published_scores(self):
        self.assertEqual(len(self.single), 32056)
        for key, data in tables(self.baseline, self.single).items():
            self.assertEqual((DEST / key).read_text(encoding="utf-8"), data)
        actual = sha256(figure().encode()).hexdigest()
        self.assertEqual(actual, "fa6c408ec40f15d386666a411e951d5797c34bc63b7eb4b47fdb11988c3fc228")

    def test_prefill_probes(self):
        prompts = {r[3] for r in self.single if r[0] == "gsm8k"}
        tested = []
        for mode in ("w4a16", "w16a4"):
            data = json.loads((DEST / "checks" / f"{mode}.json").read_text())
            self.assertEqual(data["mode"], mode)
            self.assertEqual(data["batch"], 16)
            self.assertTrue(data["no_cache"]["logits_equal"])
            self.assertTrue(data["changed_pad_token"]["logits_equal"])
            tested.append(set(data["prompt_sha256"]))
            self.assertEqual(len(tested[-1]), 16)
            self.assertTrue(tested[-1] <= prompts)
        self.assertEqual(tested[0], tested[1])

    def test_prompt_change(self):
        changed = [self.single[0].copy(), *self.single[1:]]
        changed[0][3] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Reference prompt mismatch"):
            match(self.baseline, changed)

    def test_reference_scores_and_macro(self):
        with (DEST / "scores.csv").open(encoding="utf-8") as f:
            all_rows = list(csv.DictReader(f))
        with (DEFAULT / "scores.csv").open(encoding="utf-8") as f:
            baseline = {r["task"]: r for r in csv.DictReader(f)}
        for row in all_rows:
            if row["task"] == "MC-6":
                self.assertEqual(int(row["n"]), 30737)
                for mode in FOUR:
                    k = mode + "_pct"
                    expected = mean(float(r[k]) for r in all_rows if r["metric"] == "acc")
                    self.assertAlmostEqual(float(row[k]), expected, places=5)
            else:
                b = baseline[row["task"]]
                for field in ["n", "bf16_correct", "w4a4_correct", "metric"]:
                    self.assertEqual(row[field], b[field])
