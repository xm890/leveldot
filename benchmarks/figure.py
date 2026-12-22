"""Render the README comparison from the archived medians, without plotting libraries."""

import argparse
from pathlib import Path

from .report import DEFAULT, measurements


def figure(folder=DEFAULT):
    d = measurements(folder)
    stages = d["graph", "prefill"], d["graph", "decode"], d["graph", "request"]
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="342" viewBox="0 0 1080 342" role="img" aria-labelledby="title desc">',
        '<title id="title">BF16 and W4A4 on LLaMA-2-7B with CUDA Graph</title>',
        '<desc id="desc">The first two panels show fixed-input throughput. The last panel shows median time for one greedy request. The panels have independent scales.</desc>',
        '<rect width="1080" height="342" rx="16" fill="#F6F8FC"/>',
        '<g font-family="Helvetica Neue, Arial, sans-serif" fill="#162942">',
    ]

    def text(x, y, value, size=16, color="#162942", weight=400, anchor="start"):
        items.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{value}</text>'
        )

    text(28, 38, "LLaMA-2-7B   /   RTX 3090", 22, weight=700)
    text(1052, 37, "Batch 1     ·     CUDA Graph     ·     Median", 16, "#445773", 500, "end")
    for i, (v, title, sub) in enumerate(
        zip(
            stages,
            ("Prefill", "Decode", "Full request"),
            (
                "2,048 input tokens",
                "512 prompt + 128 fixed steps",
                "2,048 in + 128 greedy tokens",
            ),
        )
    ):
        x = 16 + i * 352
        best = "both" if i == 2 else "opt"
        ratio = v["bf16"] / v[best] if i == 2 else v[best] / v["bf16"]
        items.append(
            f'<rect x="{x}" y="58" width="344" height="266" rx="11" fill="#FFFFFF" stroke="#DFE6F0"/>'
        )
        text(x + 16, 92, title, 21, weight=700)
        text(x + 326, 92, f"{ratio:.2f}×", 22, "#006B60", 700, "end")
        text(x + 16, 116, sub, 15, "#53647B")
        scale = max(v[k] for k in ("bf16", "ref", best))
        for j, (key, label, color) in enumerate(
            [
                ("bf16", "BF16", "#637797"),
                ("ref", "W4A4 · explicit", "#ADBAD0"),
                (best, "W4A4 · optimized", "#008879"),
            ]
        ):
            y = 151 + j * 51
            value = v[key]
            text(x + 16, y, label, 15, weight=500)
            text(
                x + 326,
                y,
                f"{value:.3f} s" if i == 2 else f"{value:,.2f} tok/s",
                15,
                weight=600,
                anchor="end",
            )
            items.append(
                f'<rect x="{x + 16}" y="{y + 9}" width="310" height="10" rx="4" fill="#ECF0F6"/>'
            )
            items.append(
                f'<rect x="{x + 16}" y="{y + 9}" width="{310 * value / scale:.2f}" height="10" rx="4" fill="{color}"/>'
            )
        text(x + 16, 303, "Lower is better" if i == 2 else "Higher is better", 14, "#53647B")
        text(x + 326, 303, "Speedup vs BF16", 14, "#53647B", 400, "end")
    return "\n".join(items + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT)
    parser.add_argument(
        "--out", type=Path, default=DEFAULT.parents[1] / "docs" / "performance.svg"
    )
    args = parser.parse_args()
    args.out.write_text(figure(args.results), encoding="utf-8")
