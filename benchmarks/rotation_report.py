"""Paired changes after signed Hadamard rotation, with the original BF16 gap."""

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .ablation_report import DEST as ABLATION
from .ablation_report import SINGLE_COLS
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

DEST = DEFAULT.parent / "hadamard"
MODES = ("w4a4h", "w16a4h")
ROTATED_COLS = [k.replace("w4a4", "w16a4h").replace("bf16", "w4a4h") for k in COLS]
HEAD = [
    "task",
    "metric",
    "mode",
    "n",
    "bf16_correct",
    "before_correct",
    "after_correct",
    "bf16_pct",
    "before_pct",
    "after_pct",
    "delta_pp",
    "remaining_gap_pp",
    "recovery_pct",
    "wrong_to_right",
    "right_to_wrong",
    "lo95_pp",
    "hi95_pp",
]


def join(base, single, rotated):
    """Pair by task/subject/ID and verify the *original* prompt hashes."""
    for dataset in (base, single, rotated):
        summarize(dataset)
    b = {tuple(row[:3]): row for row in base}
    s = {tuple(row[:3]): row for row in single}
    tasks = defaultdict(list)
    subjects = defaultdict(list)
    for r in rotated:
        key = tuple(r[:3])
        validate(
            key in b and key in s and b[key][3] == s[key][3] == r[3],
            f"Unmatched prompt: {key}",
        )
        validate(len(b[key]) == len(s[key]) == len(r) == len(COLS), key)
        out = []
        for k in (4, 6, 8):
            vals = (b[key][k], b[key][k + 1], r[k], s[key][k + 1], r[k + 1])
            validate(all(v in (0, 1) for v in vals) or all(v == "" for v in vals), key)
            out.append(vals)
        if key[0] == "gsm8k":
            validate(all(x <= y and x <= z for x, y, z in zip(*out)), key)
        tasks[key[0]].append(out)
        if key[0] == "mmlu":
            subjects[key[1]].append(out)
    return tasks, subjects


def measure(rows, mode, metric=0):
    """Return scores, paired SE^2 of after-before, and discordant pair counts."""
    idx = {"w4a4": 1, "w16a4": 3}[mode]
    triples = [(v[metric][0], v[metric][idx], v[metric][idx + 1]) for v in rows]
    n = len(triples)
    counts = list(map(sum, zip(*triples)))
    gained = sum(curr > old for _, old, curr in triples)
    lost = sum(curr < old for _, old, curr in triples)
    diff = gained - lost
    validate(counts[2] - counts[1] == diff, "Inconsistent number of changed scores")
    se2 = 1e4 * (gained + lost - diff**2 / n) / (n * (n - 1))
    return n, counts, [100 * k / n for k in counts], se2, gained, lost


def output(label, metric, mode, m):
    n, counts, (base, old, new), se2, gained, lost = m
    delta = new - old
    half = 1.96 * math.sqrt(se2)
    recovery = f"{100 * delta / (base - old):.6f}" if base > old else ""
    return [
        label,
        metric,
        mode,
        n,
        *counts,
        *(f"{v:.6f}" for v in (base, old, new, delta, base - new)),
        recovery,
        gained,
        lost,
        f"{delta - half:.6f}",
        f"{delta + half:.6f}",
    ]


def tables(base, single, rotated):
    tasks, subjects = join(base, single, rotated)
    primary, aux, detail = [], [], []
    for mode in ("w4a4", "w16a4"):
        mc = []
        for task in TASKS:
            name = NAMES[task]
            items = tasks[task]
            values = measure(items, mode)
            if task != "gsm8k":
                mc.append(values)
                primary.append(output(name, "acc", mode, values))
            else:
                avg = [mean(c) for c in zip(*(x[2] for x in mc))]
                variance = sum(x[3] for x in mc) / len(mc) ** 2
                macro = (sum(x[0] for x in mc), [""] * 3, avg, variance, "", "")
                primary.append(output("MC-6", "macro_acc", mode, macro))
                primary.append(output(name, "strict_match", mode, values))
                aux.append(output(name, "flexible_match", mode, measure(items, mode, 1)))
                aux.append(output(name, "format_match", mode, measure(items, mode, 2)))
            if task in NORMALIZED:
                aux.append(output(name, "acc_norm", mode, measure(items, mode, 1)))
        for name, items in sorted(subjects.items()):
            detail.append(output(name, "acc", mode, measure(items, mode)))
    return {
        "scores.csv": table(HEAD, primary),
        "auxiliary.csv": table(HEAD, aux),
        "mmlu.csv": table(HEAD, detail),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=DEFAULT / "pairs.csv.gz")
    p.add_argument("--ablation", type=Path, default=ABLATION / "pairs.csv.gz")
    p.add_argument("--from-runs", type=Path, help="Directory with the two new GPU runs")
    p.add_argument(
        "--out", type=Path, help="A new directory for paired records and score tables"
    )
    args = p.parse_args()
    data = (
        compact(read_run(args.from_runs, MODES), ROTATED_COLS)
        if args.from_runs
        else (DEST / "pairs.csv.gz").read_bytes()
    )
    scores = tables(
        unpack(args.reference.read_bytes()),
        unpack(args.ablation.read_bytes(), SINGLE_COLS),
        unpack(data, ROTATED_COLS),
    )
    if args.out:
        args.out.mkdir(exist_ok=False, parents=True)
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
