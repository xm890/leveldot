"""Compare ordinary task accuracy and GSM8K strict match on one 0–100% scale."""

import argparse
import csv
from pathlib import Path

from .downstream_report import DEFAULT


def figure(folder=DEFAULT):
    with (folder / "scores.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 7 and rows[-1]["metric"] == "strict_match"
    navy, slate, teal = "#162942", "#637797", "#008879"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="530" viewBox="0 0 1080 530" role="img" aria-labelledby="title desc">',
        '<title id="title">LLaMA-2-7B downstream scores, BF16 and W4A4</title>',
        '<desc id="desc">Paired bars share a 0 to 100 percent scale. Change is W4A4 minus BF16 in percentage points. GSM8K uses strict numeric answer matching.</desc>',
        '<rect width="1080" height="530" rx="16" fill="#F6F8FC"/>',
        '<g font-family="Helvetica Neue, Arial, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, label, size=17, color=navy, weight=500, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{label}</text>'
        )

    def line(x1, y1, x2, y2):
        out.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="#E1E7EF"/>')

    text(28, 39, "LLaMA-2-7B   /   Downstream evaluation", 22, weight=700)
    n = sum(int(r["n"]) for r in rows)
    text(
        1052, 38, f"{n:,} paired questions    ·    RTX 3090", 16, "#445773", 500, "end"
    )
    out.append(
        '<rect x="16" y="60" width="1048" height="420" rx="10" fill="white" stroke="#DFE6F0"/>'
    )
    text(32, 92, "Task", 15, weight=700)
    text(241, 92, "Questions", 15, weight=700, anchor="end")
    for x, label, color in [
        (788, "BF16", slate),
        (902, "W4A4", teal),
        (1044, "Change (pp)", navy),
    ]:
        text(x, 92, label, 15, color, 700, "end")
    for j in range(5):
        x = 280 + j * 102
        text(x, 92, f"{25 * j}%", 13, "#5E7086", 400, "middle")
        line(x, 106, x, 468)
    line(32, 106, 1046, 106)
    line(32, 409, 1046, 409)
    for i, r in enumerate(rows):
        y = 132 + i * 50 + (11 if i == 6 else 0)
        text(32, y + 6, r["task"], 17, weight=600)
        text(241, y + 6, f"{int(r['n']):,}", 16, "#445773", 400, "end")
        a, b = [
            100 * int(r[key]) / int(r["n"]) for key in ("bf16_correct", "w4a4_correct")
        ]
        for val, offset, color, x in [(a, -11, slate, 788), (b, 2, teal, 902)]:
            out.append(
                f'<rect x="280" y="{y + offset}" width="{4.08 * val:.2f}" height="9" rx="3" fill="{color}"/>'
            )
            text(x, y + 6, f"{val:.2f}%", 17, color, 600, "end")
        text(1044, y + 6, f"{b - a:+.2f}", 17, navy, 600, "end")
    text(
        28,
        511,
        "0-shot accuracy on the first six tasks     ·     4-shot strict match on GSM8K",
        15,
        "#445773",
    )
    text(1052, 511, "Change = W4A4 − BF16", 15, "#445773", 500, "end")
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT)
    parser.add_argument(
        "--out", type=Path, default=DEFAULT.parents[1] / "docs" / "downstream.svg"
    )
    args = parser.parse_args()
    args.out.write_text(figure(args.results), encoding="utf-8")
