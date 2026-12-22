"""Match GPTQ answers to previous BF16, W4A4 and rotated W4A4 results on CPU."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .downstream_report import (
    DEFAULT,
    NAMES,
    NORMALIZED,
    TASKS,
    compact,
    summarize,
    table,
    unpack,
    validate,
)
from .rotation_report import DEST as ROTATION
from .rotation_report import ROTATED_COLS

DEST = DEFAULT.parent / "gptq"
COLUMNS = ["task", "subject", "doc_id", "prompt_sha256", "correct", "auxiliary", "format"]
HEADER = [
    "task",
    "metric",
    "n",
    "bf16_correct",
    "w4a4_correct",
    "hadamard_correct",
    "gptq_correct",
    "bf16_pct",
    "w4a4_pct",
    "hadamard_pct",
    "gptq_pct",
    "vs_hadamard_pp",
    "vs_w4a4_pp",
    "remaining_gap_pp",
    "gap_recovered_pct",
    "wrong_to_right",
    "right_to_wrong",
    "lo95_pp",
    "hi95_pp",
]


def read_runs(directory, mode="w4a4hg"):
    records = []
    for f in sorted(directory.glob(f"{mode}-*.json")):
        if f.name.endswith("-smoke.json"):
            continue
        obj = json.loads(f.read_text())
        name = obj["task"]
        task, subject = ("mmlu", name[5:]) if name.startswith("mmlu_") else (name, "")
        validate(task in TASKS and obj["mode"] == mode, f)
        validate(
            obj["batch"] == (8 if subject else 16)
            and obj["shots"] == (4 if task == "gsm8k" else 0),
            f,
        )
        items = obj["items"]
        validate(obj["count"] == len(items) > 0, f)
        if task != "gsm8k":
            for j, metric in enumerate(
                ["acc", "acc_norm"] if task in NORMALIZED else ["acc"]
            ):
                validate(abs(mean(r[2 + j] for r in items) - obj["scores"][metric]) < 1e-9, f)
        for r in items:
            validate(len(r) == (5 if task == "gsm8k" else 4 if task in NORMALIZED else 3), f)
            records.append([task, subject, *r, *([""] * (5 - len(r)))])
    return sorted(records)


def match(base, rotation, new):
    for records in (base, rotation):
        summarize(records)
    b = {tuple(r[:3]): r for r in base}
    h = {tuple(r[:3]): r for r in rotation}
    tasks, subjects = defaultdict(list), defaultdict(list)
    seen = set()
    for row in new:
        k = tuple(row[:3])
        validate(k not in seen and len(row) == 7, f"Duplicate or malformed row: {k}")
        seen.add(k)
        validate(k in b and k in h and b[k][3] == h[k][3] == row[3], f"Input mismatch: {k}")
        scored = []
        for i, j in enumerate((4, 6, 8)):
            values = b[k][j], b[k][j + 1], h[k][j], row[4 + i]
            validate(all(v in (0, 1) for v in values) or all(v == "" for v in values), k)
            scored.append(values)
        if k[0] == "gsm8k":
            validate(all(a <= e and a <= c for a, e, c in zip(*scored)), k)
        tasks[k[0]].append(scored)
        if k[1]:
            subjects[k[1]].append(scored)
    validate(len(new) == sum(TASKS.values()) and seen == set(b) == set(h), "Incomplete runs")
    return tasks, subjects


def metric(rows, index=0):
    obs = [r[index] for r in rows]
    n = len(obs)
    counts = list(map(sum, zip(*obs)))
    gain = sum(g > h for _, _, h, g in obs)
    loss = sum(h > g for _, _, h, g in obs)
    validate(gain - loss == counts[3] - counts[2], "Paired count mismatch")
    sem2 = 1e4 * (gain + loss - (gain - loss) ** 2 / n) / (n * (n - 1))
    return n, counts, [100 * v / n for v in counts], sem2, gain, loss


def output(name, what, measurement):
    n, counts, pct, var, gain, loss = measurement
    bf, w, h, g = pct
    delta = g - h
    half = 1.96 * math.sqrt(var)
    recovery = f"{100 * delta / (bf - h):.6f}" if bf > h else ""
    return [
        name,
        what,
        n,
        *counts,
        *(f"{v:.6f}" for v in [*pct, delta, g - w, bf - g]),
        recovery,
        gain,
        loss,
        f"{delta - half:.6f}",
        f"{delta + half:.6f}",
    ]


def tables(base, rotation, new):
    tasks, subjects = match(base, rotation, new)
    main, mc, aux = [], [], []
    for task in TASKS:
        label = NAMES[task]
        v = tasks[task]
        item = metric(v)
        if task == "gsm8k":
            avg = [mean(x) for x in zip(*(r[2] for r in mc))]
            macro = (
                sum(r[0] for r in mc),
                [""] * 4,
                avg,
                sum(r[3] for r in mc) / len(mc) ** 2,
                "",
                "",
            )
            main.append(output("MC-6", "macro_acc", macro))
            main.append(output(label, "strict_match", item))
            aux.extend(
                [
                    output(label, "flexible_match", metric(v, 1)),
                    output(label, "format_match", metric(v, 2)),
                ]
            )
        else:
            mc.append(item)
            main.append(output(label, "acc", item))
        if task in NORMALIZED:
            aux.append(output(label, "acc_norm", metric(v, 1)))
    by_subject = [output(label, "acc", metric(v)) for label, v in sorted(subjects.items())]
    return {
        "scores.csv": table(HEADER, main),
        "mmlu.csv": table(HEADER, by_subject),
        "auxiliary.csv": table(HEADER, aux),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-runs", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--reference", type=Path, default=DEFAULT / "pairs.csv.gz")
    p.add_argument("--rotation", type=Path, default=ROTATION / "pairs.csv.gz")
    a = p.parse_args()
    packed = (
        compact(read_runs(a.from_runs), COLUMNS)
        if a.from_runs
        else (DEST / "answers.csv.gz").read_bytes()
    )
    scores = tables(
        unpack(a.reference.read_bytes()),
        unpack(a.rotation.read_bytes(), ROTATED_COLS),
        unpack(packed, COLUMNS),
    )
    if a.out:
        a.out.mkdir(parents=True, exist_ok=False)
        (a.out / "answers.csv.gz").write_bytes(packed)
        for name, text in scores.items():
            (a.out / name).write_text(text, encoding="utf8")
    elif not a.from_runs:
        for name, text in scores.items():
            validate((DEST / name).read_text(encoding="utf8") == text, name)
    print(scores["scores.csv"])


if __name__ == "__main__":
    main()
