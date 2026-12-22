"""Recompute GPTQ self-calibration vs. WikiText-2 on exactly matched questions."""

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
    table,
    unpack,
    validate,
)
from .gptq_report import COLUMNS, match, read_runs
from .gptq_report import DEST as WIKI
from .rotation_report import DEST as ROTATION
from .rotation_report import ROTATED_COLS

DEST = DEFAULT.parent / "self_calibration"
FOUR = ("winogrande", "arc_challenge", "arc_easy", "piqa")
HEADER = [
    "task",
    "metric",
    "n",
    "bf16_correct",
    "w4a4_correct",
    "hadamard_correct",
    "wiki_gptq_correct",
    "self_gptq_correct",
    "bf16_pct",
    "w4a4_pct",
    "hadamard_pct",
    "wiki_gptq_pct",
    "self_gptq_pct",
    "vs_wiki_pp",
    "vs_hadamard_pp",
    "gap_to_bf16_pp",
    "wrong_to_right",
    "right_to_wrong",
    "lo95_pp",
    "hi95_pp",
]


def references():
    return (
        unpack((DEFAULT / "pairs.csv.gz").read_bytes()),
        unpack((ROTATION / "pairs.csv.gz").read_bytes(), ROTATED_COLS),
        unpack((WIKI / "answers.csv.gz").read_bytes(), COLUMNS),
    )


def paired(base, rotated, wiki, generated):
    # match also validates task coverage, scores and GSM8K auxiliary measurements.
    match(base, rotated, wiki)
    match(base, rotated, generated)
    tasks = defaultdict(list)
    subjects = defaultdict(list)
    original, had, old = ({tuple(r[:3]): r for r in group} for group in (base, rotated, wiki))
    for new in generated:
        k = tuple(new[:3])
        row = []
        for i, j in enumerate((4, 6, 8)):
            row.append(
                (original[k][j], original[k][j + 1], had[k][j], old[k][i + 4], new[i + 4])
            )
        tasks[k[0]].append(row)
        if k[1]:
            subjects[k[1]].append(row)
    return tasks, subjects


def metric(rows, index=0):
    obs = [r[index] for r in rows]
    n = len(obs)
    totals = list(map(sum, zip(*obs)))
    gain = sum(row[-1] > row[-2] for row in obs)
    loss = sum(row[-1] < row[-2] for row in obs)
    validate(totals[-1] - totals[-2] == gain - loss, "Paired difference")
    variance = 1e4 * (gain + loss - (gain - loss) ** 2 / n) / (n * (n - 1))
    return n, totals, [100 * v / n for v in totals], gain, loss, variance


def macro(items):
    avgs = [mean(col) for col in zip(*(v[2] for v in items))]
    return (
        sum(v[0] for v in items),
        [""] * 5,
        avgs,
        "",
        "",
        sum(v[5] for v in items) / len(items) ** 2,
    )


def render(label, measure, values):
    n, counts, pcts, gain, loss, variance = values
    bf, _, h, wt, sc = pcts
    delta = sc - wt
    radius = 1.96 * math.sqrt(variance)
    return [
        label,
        measure,
        n,
        *counts,
        *(f"{v:.6f}" for v in [*pcts, delta, sc - h, bf - sc]),
        gain,
        loss,
        f"{delta - radius:.6f}",
        f"{delta + radius:.6f}",
    ]


def tables(base, rotated, wiki, generated, *, header=HEADER):
    tasks, subjects = paired(base, rotated, wiki, generated)
    mc = []
    main = []
    aux = []
    ref = []
    for key in TASKS:
        label = NAMES[key]
        v = tasks[key]
        m = metric(v)
        if key == "gsm8k":
            main.append(render("MC-6", "macro_acc", macro(mc)))
            main.append(render(label, "strict_match", m))
            aux.append(render(label, "flexible_match", metric(v, 1)))
            aux.append(render(label, "format_match", metric(v, 2)))
        else:
            mc.append(m)
            main.append(render(label, "acc", m))
            if key in NORMALIZED:
                aux.append(render(label, "acc_norm", metric(v, 1)))
    four = []
    for key in FOUR:
        index = int(key in NORMALIZED)
        m = metric(tasks[key], index)
        four.append(m)
        ref.append(render(NAMES[key], "acc_norm" if index else "acc", m))
    ref.append(render("Mean-4", "macro", macro(four)))
    mmlu = [render(k, "acc", metric(v)) for k, v in sorted(subjects.items())]
    return {
        key: table(header, rows)
        for key, rows in [
            ("scores.csv", main),
            ("mmlu.csv", mmlu),
            ("auxiliary.csv", aux),
            ("four_tasks.csv", ref),
        ]
    }


def validate_protocol(meta, gen):
    prev = json.loads((WIKI / "calibration.json").read_text())
    for k in (
        "mode",
        "seed",
        "block",
        "group",
        "damp",
        "calibration_shape",
        "batch",
        "static_group_scales",
        "act_order",
    ):
        validate(prev[k] == meta[k], f"GPTQ setting changed: {k}")
    validate(
        meta["input_sha256"] == gen["input_sha256"] != prev["input_sha256"],
        "Wrong calibration tokens",
    )
    validate(
        gen["shape"] == [128, 2048] and gen["unique_rows"] == 128,
        "Unexpected calibration size",
    )
    validate(
        len(set(gen["batches"])) == 16
        and gen["temperature"] == 1.0
        and gen["top_k"] is None
        and gen["top_p"] == 1.0,
        "Sampling settings",
    )
    validate((gen["bos"], gen["eos"], gen["dtype"]) == (1, 2, "bfloat16"), "Teacher")
    validate(len(meta["layers"]) == len(prev["layers"]) == 32, "Incomplete calibration")
    for a, b in zip(meta["layers"], prev["layers"]):
        validate(len(a) == len(b) == 7, "Incomplete layer")
        for u, v in zip(a, b):
            validate(
                (u["name"], u["n_weights"]) == (v["name"], v["n_weights"]),
                "Projection mismatch",
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-runs", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--generated", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.from_runs and not (a.generated and a.checkpoint and a.out):
        p.error("Supply --generated, --checkpoint and --out for new runs")
    if not a.from_runs and any([a.generated, a.checkpoint, a.out]):
        p.error("Supply --from-runs")
    paths = {
        "calibration.json": (a.checkpoint or DEST) / "calibration.json",
        "generator.json": (a.generated or DEST) / "generator.json",
        "shape.json": a.from_runs / "checks" / "w4a4hg.json"
        if a.from_runs
        else DEST / "shape.json",
    }
    metadata = {k: json.loads(p.read_text()) for k, p in paths.items()}
    validate_protocol(metadata["calibration.json"], metadata["generator.json"])
    check = metadata["shape.json"]
    validate(
        check["mode"] == "w4a4hg"
        and check["no_cache"]["logits_equal"]
        and check["changed_pad_token"]["logits_equal"],
        "Shape check failed",
    )
    packed = (
        compact(read_runs(a.from_runs), COLUMNS)
        if a.from_runs
        else (DEST / "answers.csv.gz").read_bytes()
    )
    result = tables(*references(), unpack(packed, COLUMNS))
    if a.out:
        a.out.mkdir(exist_ok=False, parents=True)
        (a.out / "answers.csv.gz").write_bytes(packed)
        for k, v in metadata.items():
            (a.out / k).write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")
        for k, v in result.items():
            (a.out / k).write_text(v)
    else:
        for k, v in result.items():
            validate((DEST / k).read_text() == v, k)
    print(result["scores.csv"])
    print(result["four_tasks.csv"])


if __name__ == "__main__":
    main()
