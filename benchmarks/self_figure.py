"""Display paired accuracy changes for calibration ablations."""

import argparse
import csv
import math

from .self_report import DEST


def figure(root=DEST, *, omni=False):
    if omni:
        title = "GPTQ vs OmniQuant adaptation on LLaMA-2-7B"
        description = (
            "Paired changes from GPTQ to E2M1-adapted OmniQuant, same self-calibration data."
        )
        heading = "Self-calibration"
        setup = "LLaMA-2-7B    /    W4A4 + Hadamard    /    128 × 2,048 tokens"
        contrast = "OmniQuant minus GPTQ    /    95% interval"
        previous, current, delta = "self_gptq_pct", "omni_pct", "vs_gptq_pp"
    else:
        title = "Switching GPTQ calibration data on LLaMA-2-7B"
        description = "The change in accuracy in percentage points from WikiText-2 to self-generated calibration, with approximate paired 95 percent intervals."
        heading = "GPTQ calibration data"
        setup = "LLaMA-2-7B    /    W4A4 + Hadamard + GPTQ    /    128 × 2,048 tokens"
        contrast = "Self minus WikiText-2    /    95% interval"
        previous, current, delta = "wiki_gptq_pct", "self_gptq_pct", "vs_wiki_pp"

    with (root / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root / "four_tasks.csv").open() as f:
        rows.append(list(csv.DictReader(f))[-1])
    ink, gray, green, rust = "#142C40", "#506477", "#00695F", "#A53B25"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1170" height="650" viewBox="0 0 1170 650" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{description}</desc>',
        '<rect width="1170" height="650" fill="#F3F7FB" rx="16"/>',
        '<g font-family="Helvetica Neue,Arial,sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, s, sz=16, c=ink, bold=500, align="end"):
        svg.append(
            f'<text x="{x:.1f}" y="{y}" fill="{c}" font-size="{sz}" font-weight="{bold}" text-anchor="{align}">{s}</text>'
        )

    def line(x, y, a, b, c="#DCE5EC", w=1):
        svg.append(
            f'<path d="M{x:.1f} {y}L{a:.1f} {b}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>'
        )

    text(25, 37, heading, 24, ink, 700, "start")
    text(
        1140,
        36,
        setup,
        16,
        gray,
    )
    svg.append(
        '<rect x="15" y="58" width="1140" height="508" rx="11" fill="white" stroke="#DBE5EE"/>'
    )
    svg.append('<rect x="16" y="381" width="1138" height="45" fill="#E7F2F4"/>')
    text(31, 92, "Task", 15, gray, 700, "start")
    columns = (
        (273, "BF16", "bf16_pct"),
        (395, "GPTQ" if omni else "WikiText-2", previous),
        (504, "OmniQuant" if omni else "Self", current),
        (599, "Δ pp", delta),
    )
    for x, title, _ in columns:
        text(x, 92, title, 15, gray, 700)
    text(660, 92, contrast, 15, gray, 700, "start")
    line(30, 109, 1135, 109)
    extent = max(abs(float(r[c])) for r in rows for c in ("lo95_pp", "hi95_pp"))
    step = max(1, math.ceil(extent / 4))
    limit = max(2, math.ceil(extent / step)) * step

    def pos(v):
        return 888 + v * 235 / limit

    for v in range(-limit, limit + 1, step):
        x = pos(v)
        line(x, 110, x, 535, "#758B9D" if v == 0 else "#DBE5ED", 1.5 if v == 0 else 1)
        text(x, 555, str(v), 14, gray, 500, "middle")
    for i, r in enumerate(rows):
        y = 134 + 45 * i + (11 if i >= 7 else 0)
        weight = 700 if i in (6, 7, 8) else 500
        text(
            31,
            y + 6,
            {"MC-6": "MC-6 mean", "Mean-4": "RoSpike set"}.get(r["task"], r["task"]),
            17,
            ink,
            weight,
            "start",
        )
        v = float(r[delta])
        color = green if v > 0 else rust if v < 0 else gray
        for x, _, key in columns[:-1]:
            text(x, y + 6, f"{float(r[key]):.2f}%", 17, ink, 700 if x == 504 else weight)
        text(599, y + 6, f"{v:+.2f}", 17, color, 700)
        left, right = pos(float(r["lo95_pp"])), pos(float(r["hi95_pp"]))
        line(left, y, right, y, color, 2)
        for x in (left, right):
            line(x, y - 5, x, y + 5, color, 2)
        svg.append(
            f'<circle cx="{pos(v):.1f}" cy="{y}" r="5.2" fill="{color}" stroke="white" stroke-width="1.5"/>'
        )
    text(
        25,
        597,
        "MC-6 averages six zero-shot accuracies. GSM8K is scored separately using four-shot strict match.",
        16,
        gray,
        500,
        "start",
    )
    text(
        25,
        624,
        "RoSpike set uses four overlapping tasks. ARC and PIQA use length-normalized scoring in that row only.",
        16,
        gray,
        500,
        "start",
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omni", action="store_true")
    args = parser.parse_args()
    directory = DEST.parent / "omni" if args.omni else DEST
    filename = "omni.svg" if args.omni else "self_calibration.svg"
    (DEST.parents[1] / "docs" / filename).write_text(
        figure(directory, omni=args.omni), encoding="utf8"
    )
