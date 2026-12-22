"""CPU-only regression checks for calibration data and paired benchmarks."""

import csv
import json
import unittest
from hashlib import sha256
from statistics import mean

from benchmarks.self_figure import figure
from benchmarks.self_report import (
    COLUMNS,
    DEST,
    HEADER,
    WIKI,
    macro,
    metric,
    paired,
    references,
    render,
    tables,
    unpack,
    validate_protocol,
)


def load_rows(folder, name="scores.csv"):
    with (folder / name).open() as f:
        return list(csv.DictReader(f))


class Comparisons(unittest.TestCase):
    def test_sign_and_pairing(self):
        records = [[(1, 0, 0, 1, 0)], [(1, 0, 0, 0, 1)], [(1, 0, 0, 0, 1)], [(1, 0, 0, 1, 1)]]
        x = metric(records)
        self.assertEqual(x[3:5], (2, 1))
        r = dict(zip(HEADER, render("example", "acc", x)))
        self.assertEqual(float(r["vs_wiki_pp"]), 25.0)
        self.assertEqual(float(r["gap_to_bf16_pp"]), 25.0)
        other = metric([[(1, 1, 1, 1, 0)]] * 6)
        self.assertEqual(macro([x, other])[2][-1], 37.5)

    def test_inputs(self):
        meta = json.loads((DEST / "calibration.json").read_text())
        generator = json.loads((DEST / "generator.json").read_text())
        validate_protocol(meta, generator)
        for change in (
            {"damp": 0.02},
            {"input_sha256": "changed"},
            {"layers": meta["layers"][:-1]},
        ):
            with self.assertRaises(ValueError):
                validate_protocol({**meta, **change}, generator)
        self.assertLessEqual(generator["segments"], 128 + generator["eos_total"])
        self.assertGreaterEqual(generator["segments"], generator["eos_total"])
        self.assertGreater(generator["segments"], 128)
        shape = json.loads((DEST / "shape.json").read_text())
        before = json.loads((WIKI / "checks" / "w4a4hg.json").read_text())
        self.assertEqual(before["prompt_sha256"], shape["prompt_sha256"])
        for k in ("no_cache", "changed_pad_token"):
            self.assertTrue(shape[k]["logits_equal"])

    def test_paired_records(self):
        old = references()
        new = unpack((DEST / "answers.csv.gz").read_bytes(), COLUMNS)
        self.assertEqual(len(new), 32056)
        for file, text in tables(*old, new).items():
            self.assertEqual((DEST / file).read_text(), text)
        altered = new[0].copy()
        altered[3] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Input mismatch"):
            paired(*old, [altered])

    def test_chart(self):
        from xml.etree import ElementTree

        ElementTree.fromstring(figure())
        actual = sha256(figure().encode()).hexdigest()
        self.assertEqual(actual, "007675ed545d1320fcf02dbe1a6a4634cf95d20b6fe7ab91668daa55cfc25f27")

    def test_references(self):
        prev = {r["task"]: r for r in load_rows(WIKI)}
        result = load_rows(DEST)
        self.assertEqual(len(result), 8)
        for r in result:
            old = prev[r["task"]]
            self.assertEqual(r["wiki_gptq_pct"], old["gptq_pct"])
            self.assertEqual(r["bf16_pct"], old["bf16_pct"])
            self.assertEqual(r["n"], old["n"])
            if r["task"] != "MC-6":
                self.assertEqual(
                    int(r["self_gptq_correct"]) - int(r["wiki_gptq_correct"]),
                    int(r["wrong_to_right"]) - int(r["right_to_wrong"]),
                )
        self.assertAlmostEqual(
            mean(float(r["self_gptq_pct"]) for r in result[:6]),
            float(result[6]["self_gptq_pct"]),
            places=5,
        )
        subjects = load_rows(DEST, "mmlu.csv")
        self.assertEqual(len(subjects), 57)
        self.assertEqual(
            sum(int(r["self_gptq_correct"]) for r in subjects),
            int(result[5]["self_gptq_correct"]),
        )
        four = load_rows(DEST, "four_tasks.csv")
        self.assertEqual(four[-1]["n"], "6653")
        self.assertEqual(
            [r["metric"] for r in four[:4]], ["acc", "acc_norm", "acc_norm", "acc_norm"]
        )
        self.assertAlmostEqual(float(four[-1]["wiki_gptq_pct"]), 64.291009, places=5)
        self.assertAlmostEqual(
            mean(float(r["self_gptq_pct"]) for r in four[:4]),
            float(four[-1]["self_gptq_pct"]),
            places=5,
        )
