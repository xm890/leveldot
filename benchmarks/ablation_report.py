"""Recompute the paired single-operand ablation from per-question outcomes."""

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .downstream_report import (
    COLS,
    DEFAULT,
    NAMES,
    NORMALIZED,
    TASKS,
    compact,
    read_run,
    summarize,
    table,
    unpack,
    validate,
)

DEST = DEFAULT.parent / "ablation"
MODES = ("w4a16", "w16a4")
SINGLE_COLS = [x.replace("bf16", MODES[0]).replace("w4a4", MODES[1]) for x in COLS]
FOUR = ["bf16", *MODES, "w4a4"]
HEAD = [
    "task",
    "metric",
    "n",
    *(m + "_correct" for m in FOUR),
    *(m + "_pct" for m in FOUR),
    "weight_loss_pp",
    "activation_loss_pp",
    "joint_loss_pp",
    "joint_minus_sum_pp",
    "w4a16_minus_w16a4_pp",
    "gap_low95_pp",
    "gap_high95_pp",
    "w4a16_only",
    "w16a4_only",
]


def match(baseline, single):
    """Match by subject and question ID, then check hashes across experiments."""
    for records in (baseline, single):
        summarize(records)  # Counts, distinct IDs, score flags and full coverage.
    reference = {tuple(row[:3]): row for row in baseline}
    by_task, by_subject = defaultdict(list), defaultdict(list)
    for row in single:
        key = tuple(row[:3])
        old = reference.get(key)
        validate(old and old[3] == row[3], f"Reference prompt mismatch: {key}")
        validate(len(row) == len(old) == len(COLS), key)
        scores = []
        for k in (4, 6, 8):
            vals = (old[k], row[k], row[k + 1], old[k + 1])
            validate(all(x in (0, 1) for x in vals) or all(x == "" for x in vals), key)
            scores.append(vals)
        if key[0] == "gsm8k":
            for strict, loose, fmt in zip(*scores):
                validate(strict <= loose and strict <= fmt, key)
        by_task[key[0]].append(scores)
        if key[0] == "mmlu":
            by_subject[key[1]].append(scores)
    return by_task, by_subject


def stats(rows, offset=0):
    """The signed gap is W4A16 minus W16A4. Both are BF16 matmuls."""
    values = [r[offset] for r in rows]
    n = len(values)
    counts = list(map(sum, zip(*values)))
    weight_only = sum(w > a for _, w, a, _ in values)
    activation_only = sum(a > w for _, w, a, _ in values)
    diff = weight_only - activation_only
    validate(diff == counts[1] - counts[2], "Inconsistent paired counts")
    # Per-question differences are -1, 0 or 1. Use their sample variance.
    se2 = 10000 * (weight_only + activation_only - diff**2 / n) / (n * (n - 1))
    return n, counts, [100 * x / n for x in counts], se2, weight_only, activation_only


def output_row(label, metric, data):
    n, counts, pct, se2, win, loss = data
    base, w, a, joint = pct
    lw, la, total = base - w, base - a, base - joint
    gap = w - a
    radius = 1.96 * math.sqrt(se2)
    numbers = [*pct, lw, la, total, total - lw - la, gap, gap - radius, gap + radius]
    return [label, metric, n, *counts, *(f"{x:.6f}" for x in numbers), win, loss]


def tables(baseline, single):
    tasks, subjects = match(baseline, single)
    main, aux, mc = [], [], []
    for key in TASKS:
        label = NAMES[key]
        result = stats(tasks[key])
        metric = "strict_match" if key == "gsm8k" else "acc"
        main.append(output_row(label, metric, result))
        if metric == "acc":
            mc.append(result)
        if key in NORMALIZED:
            aux.append(output_row(label, "acc_norm", stats(tasks[key], 1)))
        if key == "gsm8k":
            aux.append(output_row(label, "flexible_match", stats(tasks[key], 1)))
            aux.append(output_row(label, "format_match", stats(tasks[key], 2)))
    # Equal task weights. Do not display pooled counts alongside a macro score.
    avg = [mean(z) for z in zip(*(r[2] for r in mc))]
    variance = sum(r[3] for r in mc) / len(mc) ** 2
    macro = (sum(r[0] for r in mc), [""] * 4, avg, variance, "", "")
    main.insert(-1, output_row("MC-6", "macro_acc", macro))
    detail = [output_row(name, "acc", stats(rows)) for name, rows in sorted(subjects.items())]
    return {
        "scores.csv": table(HEAD, main),
        "auxiliary.csv": table(HEAD, aux),
        "mmlu.csv": table(HEAD, detail),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT / "pairs.csv.gz",
        help="Paired BF16 and W4A4 results",
    )
    p.add_argument("--from-runs", type=Path, help="Directory of raw W4A16 and W16A4 runs")
    p.add_argument("--out", type=Path, help="A new directory for tables and paired records")
    args = p.parse_args()
    if args.from_runs:
        data = compact(read_run(args.from_runs, MODES), SINGLE_COLS)
    else:
        data = (DEST / "pairs.csv.gz").read_bytes()
    scores = tables(unpack(args.reference.read_bytes()), unpack(data, SINGLE_COLS))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "pairs.csv.gz").write_bytes(data)
        for name, text in scores.items():
            (args.out / name).write_text(text, encoding="utf-8")
    elif not args.from_runs:
        for name, text in scores.items():
            validate(
                (DEST / name).read_text(encoding="utf-8") == text,
                f"Archived results differ for {name}",
            )
    print(scores["scores.csv"])


if __name__ == "__main__":
    main()
