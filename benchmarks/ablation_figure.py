"""Render all four accuracies and paired differences with approximate intervals."""

import argparse
import csv
from math import ceil
from pathlib import Path

from .ablation_report import DEST, FOUR


def figure(directory=DEST):
    with (directory / "scores.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    navy, slate, teal, orange = "#162942", "#51637B", "#00766E", "#B74C15"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 592" width="1180" height="592" role="img" aria-labelledby="title desc">',
        '<title id="title">LLaMA-2-7B single-operand quantization accuracy</title>',
        '<desc id="desc">Accuracy by configuration. The plot shows W4A16 minus W16A4 in percentage points. Positive differences indicate a larger loss from quantizing activations. Intervals are approximate paired 95 percent intervals.</desc>',
        '<rect width="1180" height="592" rx="15" fill="#F6F8FC"/>',
        '<g font-family="Helvetica Neue, Arial, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, label, size=16, color=navy, weight=500, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{label}</text>'
        )

    def line(x, y, x1, y1, c, w=1):
        svg.append(
            f'<path d="M{x:.2f} {y:.2f}L{x1:.2f} {y1:.2f}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>'
        )

    text(28, 40, "LLaMA-2-7B   /   Weight vs. activation quantization", 23, weight=700)
    text(
        1152,
        39,
        "32,056 paired questions     ·     E2M1     ·     Group size 128",
        16,
        slate,
        500,
        "end",
    )
    svg.append(
        '<rect x="16" y="64" width="1148" height="464" rx="10" fill="white" stroke="#DFE6F0"/>'
    )
    text(31, 105, "Task", 16, weight=700)
    xs = [260, 365, 470, 575]
    for x, k, c in zip(xs, FOUR, [navy, teal, orange, navy]):
        text(x, 105, k.upper(), 16, c, 700, "end")
    left, right = 627, 1045
    center = (left + right) / 2
    bound = max(abs(float(r[k])) for r in rows for k in ("gap_low95_pp", "gap_high95_pp"))
    extent = max(2, ceil(bound / 2) * 2)
    scale = (right - left) / (2 * extent)
    text(center, 87, "W4A16 − W16A4 (pp)", 15, weight=700, anchor="middle")
    text(1142, 105, "Gap", 16, weight=700, anchor="end")
    svg.append('<rect x="18" y="410" width="1144" height="46" fill="#EFF5FA"/>')
    line(31, 121, 1142, 121, "#DFE6F0")
    line(31, 466, 1142, 466, "#DFE6F0")
    for k in (-2, -1, 0, 1, 2):
        v = k * extent / 2
        x = center + v * scale
        text(x, 111, "0" if k == 0 else f"{v:+g}", 13, slate, 400, "middle")
        line(x, 122, x, 511, ("#99AFC3" if k == 0 else "#E6EBF1"), 1.5 if k == 0 else 1)
    for i, r in enumerate(rows):
        y = 146 + 48 * i + (8 if i == 7 else 0)
        wt = 700 if i == 6 else 500
        text(31, y + 6, "MC mean" if i == 6 else r["task"], 17, weight=700 if i == 6 else 600)
        for x, key, c in zip(xs, FOUR, [navy, teal, orange, navy]):
            text(x, y + 6, f"{float(r[key + '_pct']):.2f}%", 17, c, wt, "end")
        gap, lo, hi = [
            float(r[k]) for k in ("w4a16_minus_w16a4_pp", "gap_low95_pp", "gap_high95_pp")
        ]
        c = teal if hi < 0 else orange if lo > 0 else slate
        start, end = center + lo * scale, center + hi * scale
        line(start, y, end, y, c, 2)
        for x in [start, end]:
            line(x, y - 4, x, y + 4, c, 1.8)
        svg.append(
            f'<circle cx="{center + gap * scale:.2f}" cy="{y}" r="5" fill="{c}" stroke="white" stroke-width="1"/>'
        )
        text(1142, y + 6, f"{gap:+.2f}", 17, c, 700, "end")
    text(28, 555, "Negative gap = larger weight-only loss", 15, teal, 600)
    text(415, 555, "Positive gap = larger activation-only loss", 15, orange, 600)
    text(1152, 555, "Gray = interval includes zero", 15, slate, 600, "end")
    text(
        28,
        580,
        "0-shot accuracy on six multiple-choice tasks (MC mean, equal weights)     ·     4-shot GSM8K strict match     ·     Approximate 95% paired intervals",
        14,
        slate,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=DEST)
    p.add_argument("--out", type=Path, default=DEST.parents[1] / "docs" / "ablation.svg")
    a = p.parse_args()
    a.out.write_text(figure(a.results), encoding="utf-8")
