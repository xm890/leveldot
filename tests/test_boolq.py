import csv
import json
import unittest
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


class BoolQResults(unittest.TestCase):
    def test_matched_full_validation_set(self):
        prompts = {}
        for mode in ("w4a4", "bf16"):
            raw = json.loads((ROOT / "results/boolq" / f"{mode}-boolq.json").read_text())
            self.assertEqual((raw["task"], raw["mode"], raw["shots"]), ("boolq", mode, 0))
            self.assertEqual(raw["count"], 3270)
            items = raw["items"]
            self.assertEqual(len(items), 3270)
            self.assertEqual({row[0] for row in items}, set(range(3270)))
            self.assertTrue(all(row[2] in (0, 1) for row in items))
            prompts[mode] = {row[0]: row[1] for row in items}
            self.assertEqual(len(set(prompts[mode].values())), 3270)
            self.assertAlmostEqual(raw["scores"]["acc"], mean(row[2] for row in items))
        self.assertEqual(prompts["bf16"], prompts["w4a4"])

    def test_readme_scores(self):
        readme = (ROOT / "README.md").read_text()
        raw = json.loads((ROOT / "results/boolq/w4a4-boolq.json").read_text())
        score = raw["scores"]["acc"]
        with (ROOT / "results/downstream/scores.csv").open() as handle:
            others = [
                int(row["w4a4_correct"]) / int(row["n"])
                for row in csv.DictReader(handle)
                if row["task"]
                in ("PIQA", "ARC-Easy", "ARC-Challenge", "WinoGrande", "HellaSwag")
            ]
        self.assertEqual(len(others), 5)
        table = readme.split("### Zero-shot task accuracy", 1)[1].split("### ", 1)[0]
        rows = [line.strip("|").split("|") for line in table.splitlines() if line.startswith("|")]
        scores = dict(zip((cell.strip() for cell in rows[0]), (cell.strip("* ") for cell in rows[-1])))
        self.assertEqual(scores["Method"], "Ours")
        self.assertEqual(scores["BoolQ"], f"{100 * score:.2f}")
        self.assertEqual(scores["Six-task mean"], f"{100 * mean([*others, score]):.2f}")
