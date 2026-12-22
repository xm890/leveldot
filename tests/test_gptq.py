"""Recompute paired tasks, guard the reference and inspect the GPU run records."""

import csv
import json
import unittest
from hashlib import sha256
from statistics import mean
from xml.etree import ElementTree

from benchmarks.gptq_figure import figure
from benchmarks.gptq_report import (
    COLUMNS,
    DEFAULT,
    DEST,
    HEADER,
    ROTATED_COLS,
    ROTATION,
    match,
    metric,
    output,
    tables,
    unpack,
)


def records(folder, name="scores.csv"):
    with (folder / name).open() as f:
        return list(csv.DictReader(f))


class Recovery(unittest.TestCase):
    def test_calculation(self):
        examples = [[(1, 0, 1, 0)], [(1, 0, 0, 1)], [(1, 0, 0, 1)], [(0, 0, 0, 0)]]
        row = dict(zip(HEADER, output("example", "acc", metric(examples))))
        self.assertEqual(row["wrong_to_right"], 2)
        self.assertEqual(row["right_to_wrong"], 1)
        self.assertEqual(float(row["gap_recovered_pct"]), 50.0)
        self.assertEqual(float(row["vs_hadamard_pp"]), 25.0)
        self.assertEqual(float(row["vs_w4a4_pp"]), 50.0)
        equal = [[(1, 0, 1, 1)], [(0, 0, 0, 1)]]
        row = dict(zip(HEADER, output("example", "acc", metric(equal))))
        self.assertEqual(row["gap_recovered_pct"], "")

    def test_calibration(self):
        r = json.loads((DEST / "calibration.json").read_text())
        self.assertEqual(
            (r["mode"], r["block"], r["group"], r["seed"], r["damp"]),
            ("w4a4hg", 256, 128, 2026, 0.01),
        )
        self.assertEqual(r["calibration_shape"], [128, 2048])
        self.assertTrue(r["static_group_scales"])
        self.assertFalse(r["act_order"])
        self.assertEqual(
            r["input_sha256"],
            "12e74f89a243d6f450fe6a33f6c358ca86d753b591daa317054332461cf435fd",
        )
        self.assertEqual(len(r["layers"]), 32)
        for layer in r["layers"]:
            self.assertEqual(
                {d["name"] for d in layer},
                {s + "_proj" for s in ("q", "k", "v", "o", "gate", "up", "down")},
            )
            self.assertEqual(len(layer), 7)
            for d in layer:
                self.assertTrue(0 < d["changed"] < d["n_weights"])
                self.assertTrue(0 < d["after_nmse"] < d["before_nmse"])
        ref = json.loads((DEST / "checks" / "kernel.json").read_text())
        self.assertTrue(ref["identity_matches_nearest"])
        self.assertEqual(ref["reference_code_match"], 1.0)
        self.assertLess(ref["factor_relative_error"], 1e-4)
        self.assertAlmostEqual(ref["blocked_mse"], ref["reference_mse"])
        self.assertLess(ref["blocked_mse"], ref["nearest_mse"])

    def test_first_token(self):
        prev = json.loads((ROTATION / "checks" / "w4a4h.json").read_text())
        check = json.loads((DEST / "checks" / "w4a4hg.json").read_text())
        self.assertEqual(check["mode"], "w4a4hg")
        self.assertEqual(prev["prompt_sha256"], check["prompt_sha256"])
        for k in ["no_cache", "changed_pad_token"]:
            self.assertTrue(check[k]["logits_equal"])
            self.assertEqual(check[k]["top1_equal"], 16)


class MatchedTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = unpack((DEFAULT / "pairs.csv.gz").read_bytes())
        cls.rotation = unpack((ROTATION / "pairs.csv.gz").read_bytes(), ROTATED_COLS)
        cls.new = unpack((DEST / "answers.csv.gz").read_bytes(), COLUMNS)

    def test_reproduce(self):
        self.assertEqual(len(self.new), 32056)
        for name, text in tables(self.base, self.rotation, self.new).items():
            self.assertEqual((DEST / name).read_text(encoding="utf-8"), text)
        actual = sha256(figure().encode()).hexdigest()
        self.assertEqual(actual, "0613792dedb1b152bac22dceb158e020cb0451ceddbfcf968a8e35f35dc371a9")
        ElementTree.fromstring(figure())

    def test_reject_wrong_prompt(self):
        wrong = self.new[0].copy()
        wrong[3] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Input mismatch"):
            match(self.base, self.rotation, [wrong])

    def test_reference_scores_and_macro(self):
        ref = {r["task"]: r for r in records(ROTATION) if r["mode"] == "w4a4"}
        rows = records(DEST)
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(records(DEST, "mmlu.csv")), 57)
        for r in rows:
            old = ref[r["task"]]
            for a, b in [
                ("bf16_pct", "bf16_pct"),
                ("w4a4_pct", "before_pct"),
                ("hadamard_pct", "after_pct"),
                ("n", "n"),
            ]:
                self.assertEqual(r[a], old[b])
        macro = rows[6]
        self.assertEqual(macro["task"], "MC-6")
        for k in ("gptq_pct", "vs_hadamard_pp"):
            self.assertAlmostEqual(
                float(macro[k]), mean(float(r[k]) for r in rows[:6]), places=5
            )
        self.assertEqual(
            sum(int(r["gptq_correct"]) for r in records(DEST, "mmlu.csv")),
            int(rows[5]["gptq_correct"]),
        )
