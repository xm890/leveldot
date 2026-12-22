import csv
import io
import json
import unittest
from hashlib import sha256
from statistics import mean

from benchmarks.omni_report import DEST, GPTQ, check_protocol, compare


class OmniComparison(unittest.TestCase):
    def test_calibration_protocol(self):
        meta = json.loads((DEST / "calibration.json").read_text())
        shape = json.loads((DEST / "shape.json").read_text())
        check_protocol(meta, shape)
        for mutation in (
            dict(epochs=5),
            dict(layers=meta["layers"][:-1]),
            dict(input_sha256="different"),
            dict(block=128),
        ):
            with self.assertRaises(ValueError):
                check_protocol({**meta, **mutation}, shape)
        with self.assertRaises(ValueError):
            check_protocol(meta, {**shape, "mode": "w4a4hg"})

    def test_comparison(self):
        result = compare((DEST / "answers.csv.gz").read_bytes())
        for file, data in result.items():
            self.assertEqual(data, (DEST / file).read_text())
            scores = list(csv.DictReader(io.StringIO(data)))
            with (GPTQ / file).open() as f:
                old = list(csv.DictReader(f))
            self.assertEqual(len(scores), len(old))
            for r, g in zip(scores, old):
                for key in [
                    "task",
                    "metric",
                    "n",
                    "self_gptq_pct",
                    "self_gptq_correct",
                    "bf16_pct",
                    "hadamard_pct",
                ]:
                    self.assertEqual(r[key], g[key])
                if r["metric"].startswith("macro"):
                    m = mean(
                        float(q["omni_pct"])
                        for q in scores
                        if q["metric"] in ("acc", "acc_norm")
                    )
                    self.assertAlmostEqual(float(r["omni_pct"]), m, places=5)
                else:
                    delta = int(r["wrong_to_right"]) - int(r["right_to_wrong"])
                    self.assertEqual(
                        delta, int(r["omni_correct"]) - int(r["self_gptq_correct"])
                    )
                    self.assertAlmostEqual(
                        100 * delta / int(r["n"]), float(r["vs_gptq_pp"]), places=5
                    )
        self.assertEqual(len(result["mmlu.csv"].splitlines()), 58)

    def test_same_block_replay(self):
        check = json.loads((DEST / "block_check.json").read_text())
        meta = json.loads((DEST / "calibration.json").read_text())
        self.assertEqual(check["input_sha256"], meta["input_sha256"])
        self.assertEqual(check["tokens"], 128 * 2048)
        self.assertEqual(check["block"], 31)
        self.assertEqual(
            set(check["variants"]), {"neither", "clip_only", "scale_only", "both"}
        )
        for m in check["variants"].values():
            self.assertTrue(0 < m["median_token_mse"] <= m["p99_token_mse"])
            self.assertTrue(0 <= m["top_0_1_pct_error_share"] <= 1)
            self.assertTrue(-1 <= m["mean_token_cosine"] <= 1)
        self.assertAlmostEqual(
            meta["layers"][30]["deployed_mse"], check["variants"]["both"]["mse"], places=4
        )

    def test_figure(self):
        from benchmarks.self_figure import figure

        actual = sha256(figure(DEST, omni=True).encode()).hexdigest()
        self.assertEqual(actual, "2e59d348401668e4426571c61b89e0607b4577b075b83a0724219e5de4583c99")
