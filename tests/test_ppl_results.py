import json
import math
import unittest
from pathlib import Path


class PerplexityResults(unittest.TestCase):
    def test_paired_tokens_and_reported_scores(self):
        root = Path(__file__).resolve().parents[1]
        readme = (root / "README.md").read_text().replace("**", "")
        for mode, label in [("bf16", "Floating-point baseline"), ("w4a4", "Ours")]:
            scores = []
            for dataset, count in [("wikitext2", 166), ("c4", 256)]:
                directory = root / "results" / "ppl"
                run = json.loads((directory / f"{mode}-{dataset}.json").read_text())
                source = json.loads((directory / f"{dataset}.pt.json").read_text())
                self.assertEqual((run["mode"], run["dataset"]), (mode, dataset))
                self.assertEqual(run["input_sha256"], source["token_sha256"])
                self.assertEqual(source["shape"], [count, 2048])
                self.assertEqual((run["windows"], run["length"]), (count, 2048))
                self.assertEqual(len(run["window_nll"]), count)
                self.assertEqual(run["targets"], count * 2047)
                score = math.exp(math.fsum(run["window_nll"]) / run["targets"])
                self.assertAlmostEqual(score, run["ppl"], places=9)
                scores.append(f"{score:.2f}")
            self.assertIn(
                f"| {label} | {mode.upper()} | " + " | ".join(scores) + " |",
                readme,
            )
