"""Check the experiment summary against raw data and validate documentation links."""

import re
import unittest

from benchmarks.report import DEFAULT, measurements

ROOT = DEFAULT.parents[1]


class ReadmeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = measurements(DEFAULT)
        cls.text = (ROOT / "README.md").read_text(encoding="utf-8").replace("**", "")

    def test_performance_table(self):
        prefill = self.data["graph", "prefill"]
        decode = self.data["graph", "decode"]
        latency = self.data["graph", "request"]
        for label, mode, path in (("BF16", "bf16", "bf16"), ("Ours (w/o kernel)", "ref", "ref")):
            self.assertIn(
                f"| {label} | {prefill[mode]:,.2f} | {decode[mode]:,.2f} | {latency[path]:.3f} |",
                self.text,
            )
        self.assertIn(
            f"| Ours | {prefill['opt']:,.2f} ({prefill['opt'] / prefill['bf16']:.2f}×) "
            f"| {decode['opt']:,.2f} ({decode['opt'] / decode['bf16']:.2f}×) "
            f"| {latency['both']:.3f} ({latency['bf16'] / latency['both']:.2f}×) |",
            self.text,
        )

    def test_local_links(self):
        for doc in ROOT.rglob("*.md"):
            if set(doc.relative_to(ROOT).parts) & {".venv", "runs", ".git", "venv"}:
                continue
            for href in re.findall(r"\]\(([^ )]+)\)", doc.read_text(encoding="utf-8")):
                if not href.startswith(("#", "https://", "http://")):
                    self.assertTrue((doc.parent / href.split("#")[0]).exists(), (doc, href))
