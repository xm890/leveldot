"""Recompute before/after scores and guard the direction of the paired deltas."""

import csv
import json
import unittest
from hashlib import sha256

from benchmarks.rotation_figure import figure
from benchmarks.rotation_report import (
    ABLATION,
    DEFAULT,
    DEST,
    HEAD,
    MODES,
    ROTATED_COLS,
    SINGLE_COLS,
    join,
    measure,
    output,
    tables,
    unpack,
)


class Arithmetic(unittest.TestCase):
    def test_gap_and_reversals(self):
        # One old correct answer is lost; two previously wrong answers now match.
        records = [[(1, 0, 1, 1, 0)], [(1, 0, 1, 1, 1)], [(1, 1, 0, 0, 0)], [(1, 1, 1, 0, 0)]]
        for mode, expected in (("w4a4", 25), ("w16a4", -25)):
            row = dict(zip(HEAD, output("sample", "acc", mode, measure(records, mode))))
            self.assertEqual(float(row["delta_pp"]), expected)
            self.assertEqual(float(row["recovery_pct"]), expected * 2)
            self.assertEqual(row["wrong_to_right"], 2 if expected > 0 else 0)
            self.assertEqual(row["right_to_wrong"], 1)

    def test_empty_recovery_if_no_original_gap(self):
        row = dict(
            zip(HEAD, output("sample", "acc", "w4a4", (4, [3, 3, 4], [75, 75, 100], 0, 1, 0)))
        )
        self.assertEqual(row["recovery_pct"], "")


class Rotation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = unpack((DEFAULT / "pairs.csv.gz").read_bytes())
        cls.single = unpack((ABLATION / "pairs.csv.gz").read_bytes(), SINGLE_COLS)
        cls.rot = unpack((DEST / "pairs.csv.gz").read_bytes(), ROTATED_COLS)

    def test_paired_tables_and_chart(self):
        self.assertEqual(len(self.rot), 32056)
        for name, text in tables(self.base, self.single, self.rot).items():
            self.assertEqual(text, (DEST / name).read_text(encoding="utf-8"))
        actual = sha256(figure().encode()).hexdigest()
        self.assertEqual(actual, "2635eb14a1081993102b42c9e2a271f0d9c116192d5a5e28acb0d1d6420e7557")

    def test_against_old_report(self):
        with (ABLATION / "scores.csv").open() as f:
            prev = {r["task"]: r for r in csv.DictReader(f)}
        with (DEST / "scores.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 16)
        for r in rows:
            ref = prev[r["task"]]
            self.assertEqual(r["before_pct"], ref[r["mode"] + "_pct"])
            self.assertEqual(r["bf16_pct"], ref["bf16_pct"])
            if r["metric"] == "macro_acc":
                self.assertEqual(r["n"], "30737")
                continue
            self.assertEqual(r["before_correct"], ref[r["mode"] + "_correct"])
            self.assertEqual(
                int(r["after_correct"]) - int(r["before_correct"]),
                int(r["wrong_to_right"]) - int(r["right_to_wrong"]),
            )

    def test_probes(self):
        ck = DEST / "checks"
        c = json.loads((ck / "rotation.json").read_text())
        self.assertEqual((c["block"], c["seed"], len(c["checks"])), (256, 2026, 7))
        for d in c["checks"]:
            self.assertLess(d["fp32_relative_l2"], 1e-5)
            self.assertLess(d["bf16_relative_l2"], 0.02)
        gsm = {r[3] for r in self.rot if r[0] == "gsm8k"}
        for mode in MODES:
            p = json.loads((ck / (mode + ".json")).read_text())
            self.assertEqual(p["mode"], mode)
            self.assertEqual(len(p["prompt_sha256"]), 16)
            self.assertTrue(set(p["prompt_sha256"]) <= gsm)
            self.assertTrue(p["changed_pad_token"]["logits_equal"])
            self.assertTrue(p["no_cache"]["logits_equal"])

    def test_reject_different_prompt(self):
        altered = [self.rot[0].copy(), *self.rot[1:]]
        altered[0][3] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Unmatched prompt"):
            join(self.base, self.single, altered)
