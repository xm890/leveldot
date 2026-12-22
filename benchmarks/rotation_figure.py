"""Compare point changes and uncertainty intervals from the paired scores."""

import argparse
import csv
import math
from pathlib import Path

from .rotation_report import DEST


def figure(folder=DEST):
    with (folder / "scores.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    modes = ["w4a4", "w16a4"]
    data = {(r["task"], r["mode"]): r for r in rows}
    tasks = [r["task"] for r in rows if r["mode"] == modes[0]]
    maximum = max(float(r["hi95_pp"]) for r in rows)
    minimum = min(float(r["lo95_pp"]) for r in rows)
    left = min(-1, math.floor(minimum))
    right = max(1, math.ceil(maximum))
    ink = "#152942"
    muted = "#536781"
    g = "#00756B"
    red = "#B7432A"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="586" viewBox="0 0 1220 586" role="img" aria-labelledby="t d">',
        '<title id="t">Hadamard rotation on LLaMA-2-7B</title>',
        '<desc id="d">Paired task scores before and after rotation with point changes and approximate 95 percent intervals. The middle row below the first six tasks is their arithmetic mean.</desc>',
        '<rect width="1220" height="586" rx="16" fill="#F5F8FC"/>',
        '<g font-family="Helvetica Neue, Arial, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, s, size=16, c=ink, bold=500, anchor="start"):
        out.append(
            f'<text x="{x:.2f}" y="{y:.2f}" fill="{c}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}">{s}</text>'
        )

    def line(x0, y0, x1, y1, c="#DBE4ED", w=1):
        out.append(
            f'<path d="M{x0:.2f} {y0:.2f}L{x1:.2f} {y1:.2f}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>'
        )

    text(25, 39, "LLaMA-2-7B   /   Hadamard rotation", 24, bold=700)
    text(
        1195,
        38,
        "RTX 3090   ·   E2M1   ·   Rotation block 256   ·   Quantization group 128",
        16,
        muted,
        500,
        "end",
    )
    out.append(
        '<rect x="14" y="62" width="1192" height="458" rx="12" fill="white" stroke="#DFE6F0"/>'
    )
    out.append('<rect x="15" y="419" width="1190" height="44" fill="#EAF2F8"/>')
    text(30, 98, "Task", 18, bold=700)
    text(231, 122, "BF16", 15, muted, 600, "end")
    line(30, 136, 1190, 136)
    line(30, 468, 1190, 468)
    for i, t in enumerate(tasks):
        y = 159 + i * 47 + (6 if i == 7 else 0)
        text(30, y + 6, "MC mean" if t == "MC-6" else t, 16, bold=700 if i == 6 else 600)
        text(
            231,
            y + 6,
            f"{float(data[t, modes[0]]['bf16_pct']):.2f}%",
            16,
            muted,
            600 if i == 6 else 400,
            "end",
        )
    for j, mode in enumerate(modes):
        x = 250 + j * 474
        line(x, 78, x, 507)
        text(x + 17, 93, mode.upper(), 20, bold=700)
        text(x + 84, 122, "Before", 15, muted, 500, "end")
        text(x + 171, 122, "After", 15, ink, 600, "end")
        text(x + 455, 122, "Δ (pp)", 15, ink, 600, "end")

        def px(p):
            return x + 202 + 179 * (p - left) / (right - left)

        for v in (left, 0, right):
            text(px(v), 122, f"{v:+d}" if v != 0 else "0", 13, muted, 400, "middle")
            line(
                px(v),
                136,
                px(v),
                506,
                "#A0B2C6" if v == 0 else "#E8EDF3",
                1.3 if v == 0 else 1,
            )
        for i, t in enumerate(tasks):
            r = data[t, mode]
            y = 159 + i * 47 + (6 if i == 7 else 0)
            dl, lo, hi = [float(r[k]) for k in ["delta_pp", "lo95_pp", "hi95_pp"]]
            c = g if dl > 0 else red if dl < 0 else muted
            text(x + 84, y + 6, f"{float(r['before_pct']):.2f}%", 16, muted, 500, "end")
            text(x + 171, y + 6, f"{float(r['after_pct']):.2f}%", 16, ink, 700, "end")
            text(x + 455, y + 6, f"{dl:+.2f}", 16, c, 700, "end")
            line(px(lo), y, px(hi), y, c, 2)
            for b in [lo, hi]:
                line(px(b), y - 4, px(b), y + 4, c, 1.6)
            out.append(
                f'<circle cx="{px(dl):.2f}" cy="{y}" r="5" stroke="white" fill="{c}" stroke-width="1"/>'
            )
    text(
        26,
        548,
        "Δ = after − before (percentage points)    ·    Horizontal lines show approximate 95% paired intervals.",
        15,
        muted,
    )
    text(
        26,
        572,
        "MC mean gives the six 0-shot tasks equal weight. GSM8K uses 4-shot strict answer matching.",
        15,
        muted,
    )
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=DEST)
    p.add_argument("--out", type=Path, default=DEST.parents[1] / "docs" / "hadamard.svg")
    a = p.parse_args()
    a.out.write_text(figure(a.results), encoding="utf-8")
