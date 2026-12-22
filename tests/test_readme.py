"""Check the experiment summary against raw data and validate documentation links."""

import re
import unittest
from statistics import median

from benchmarks.report import DEFAULT, measurements, read

ROOT = DEFAULT.parents[1]


class ReadmeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = measurements(DEFAULT)
        cls.text = (ROOT / "docs/benchmark-summary.md").read_text(encoding="utf-8").replace("**", "")

    def test_forward_table(self):
        for path, label in (("graph", "CUDA Graph"), ("eager", "Eager")):
            for stage in ("prefill", "decode"):
                x = self.data[path, stage]
                self.assertIn(
                    f"| {label} | {stage.title()} | {x['bf16']:,.2f} | {x['ref']:,.2f} | {x['opt']:,.2f} | {x['opt'] / x['bf16']:.2f}× |",
                    self.text,
                )

    def test_latency_table(self):
        req = read(DEFAULT, "e2e.json")["trials"]["graph"]
        latency = self.data["graph", "request"]
        for name, rows in req.items():
            first = median(row["prefill_stream_ms"] for row in rows)
            elapsed = latency[name]
            self.assertIn(
                f"| {first:.1f} ms | {elapsed:.3f} s | {128 / elapsed:.2f} | {latency['bf16'] / elapsed:.2f}× |",
                self.text,
            )

    def test_group_table(self):
        for group in ("32", "128", "row"):
            r = read(DEFAULT.parent / "group-size", f"step9_w4a4_{group}.json")
            self.assertIn(
                f"| {r['wikitext2_ppl']:.4f} | {r['c4_ppl']:.4f} | {r['prefill_ms']:.1f} ms |",
                self.text,
            )

    def test_local_links(self):
        for doc in ROOT.rglob("*.md"):
            if set(doc.relative_to(ROOT).parts) & {".venv", "runs", ".git", "venv"}:
                continue
            for href in re.findall(r"\]\(([^ )]+)\)", doc.read_text(encoding="utf-8")):
                if not href.startswith(("#", "https://", "http://")):
                    self.assertTrue((doc.parent / href.split("#")[0]).exists(), (doc, href))
