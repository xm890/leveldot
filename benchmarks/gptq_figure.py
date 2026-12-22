"""Generate a standalone accuracy and paired change chart using only the standard library."""

import csv
import math

from .gptq_report import DEST


def figure(folder=DEST):
    with (folder / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    ink, muted, green, red = "#132E43", "#536C80", "#006D62", "#AE412F"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="576" viewBox="0 0 1160 576" role="img" aria-labelledby="t desc">',
        '<title id="t">GPTQ on Hadamard-rotated W4A4</title>',
        '<desc id="desc">Four model scores in percent. Dots are changes from Hadamard alone, with approximate paired 95 percent intervals in percentage points.</desc>',
        '<rect width="1160" height="576" rx="16" fill="#F3F7FB"/>',
        '<g font-family="Helvetica Neue,Arial,sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, s, size=16, c=ink, weight=500, anchor="start"):
        out.append(
            f'<text x="{x:.2f}" y="{y}" fill="{c}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
        )

    def line(a, b, x, y, c="#DAE4EB", w=1):
        out.append(
            f'<path d="M{a:.2f} {b}L{x:.2f} {y}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>'
        )

    text(26, 38, "GPTQ after Hadamard rotation", 24, weight=700)
    text(
        1132,
        37,
        "LLaMA-2-7B   /   RTX 3090   /   E2M1   /   128 × 2,048 calibration tokens",
        15,
        muted,
        anchor="end",
    )
    out.append(
        '<rect x="14" y="60" width="1132" height="440" fill="#FFFFFF" stroke="#DBE6EF" rx="10"/>'
    )
    out.append('<rect x="15" y="385" width="1130" height="45" fill="#E6F2F4"/>')
    text(32, 93, "Task", 15, muted, 600)
    columns = ("bf16", "w4a4", "hadamard", "gptq")
    xs = (276, 374, 478, 594)
    for x, k in zip(xs, ("BF16", "W4A4", "+ H", "+ H + GPTQ")):
        text(x, 93, k, 15, green if x == 594 else muted, 700, "end")
    text(690, 93, "Δ pp", 15, muted, 700, "end")
    text(744, 93, "GPTQ effect   /   95% interval", 15, muted, 600)
    line(30, 111, 1132, 111)
    low = min(-1, math.floor(min(float(r["lo95_pp"]) for r in rows)))
    high = max(1, math.ceil(max(float(r["hi95_pp"]) for r in rows)))
    step = max(1, math.ceil((high - low) / 8))
    low = low // step * step
    high = math.ceil(high / step) * step

    def pos(v):
        return 750 + (v - low) / (high - low) * 366

    for t in range(low, high + 1, step):
        x = pos(t)
        line(x, 112, x, 474, "#8199AC" if not t else "#E0EAF2", 1.5 if not t else 1)
        text(x, 491, str(t), 13, muted, 500, "middle")
    for i, r in enumerate(rows):
        y = 137 + i * 45
        if i == 7:
            line(34, y - 21, 700, y - 21)
        weight = 700 if i == 6 else 500
        text(32, y + 6, "MC-6 mean" if i == 6 else r["task"], 17, ink, weight)
        for x, name in zip(xs, columns):
            v = float(r[name + "_pct"])
            text(
                x,
                y + 6,
                f"{v:.2f}%",
                17,
                green if name == "gptq" else ink,
                700 if name == "gptq" else weight,
                "end",
            )
        d = float(r["vs_hadamard_pp"])
        color = green if d > 0 else red if d < 0 else muted
        text(690, y + 6, f"{d:+.2f}", 17, color, 700, "end")
        left, right = pos(float(r["lo95_pp"])), pos(float(r["hi95_pp"]))
        line(left, y, right, y, color, 2)
        for end in (left, right):
            line(end, y - 4, end, y + 4, color, 2)
        out.append(
            f'<circle cx="{pos(d):.2f}" cy="{y}" r="5.5" fill="{color}" stroke="white" stroke-width="1.5"/>'
        )
    text(
        26,
        531,
        "H = signed block Hadamard rotation (256).    Δ = score with GPTQ minus score with H alone, in percentage points.",
        15,
        muted,
    )
    text(
        26,
        555,
        "MC-6 averages six zero-shot accuracies equally. GSM8K uses four-shot strict match and is reported separately.",
        15,
        muted,
    )
    return "\n".join(out + ["</g></svg>", ""])


if __name__ == "__main__":
    (DEST.parents[1] / "docs" / "gptq.svg").write_text(figure(), encoding="utf8")
