"""Verify matched task runs and recompute the packed benchmark tables on CPU."""

import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from itertools import chain
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results" / "downstream"
TASKS = {
    "piqa": 1838,
    "arc_easy": 2376,
    "arc_challenge": 1172,
    "winogrande": 1267,
    "hellaswag": 10042,
    "mmlu": 14042,
    "gsm8k": 1319,
}
NAMES = {
    "piqa": "PIQA",
    "arc_easy": "ARC-Easy",
    "arc_challenge": "ARC-Challenge",
    "winogrande": "WinoGrande",
    "hellaswag": "HellaSwag",
    "mmlu": "MMLU",
    "gsm8k": "GSM8K",
}
NORMALIZED = {"piqa", "arc_easy", "arc_challenge", "hellaswag"}
COLS = [
    "task",
    "subject",
    "doc_id",
    "prompt_sha256",
    "bf16",
    "w4a4",
    "bf16_aux",
    "w4a4_aux",
    "bf16_format",
    "w4a4_format",
]


def validate(condition, message):
    if not condition:
        raise ValueError(message)


def read_run(folder, modes=("bf16", "w4a4")):
    prefixes = tuple(m + "-" for m in modes)
    buckets = defaultdict(dict)
    for path in sorted(folder.glob("*.json")):
        if path.name.endswith("-smoke.json") or not path.name.startswith(prefixes):
            continue
        obj = json.loads(path.read_text())
        mode = obj["mode"]
        name = obj["task"]
        task = "mmlu" if name.startswith("mmlu_") else name
        validate(task in TASKS and mode in modes and path.name.startswith(mode + "-"), path)
        validate(
            obj["count"] == len(obj["items"])
            and obj["shots"] == (4 if task == "gsm8k" else 0),
            path,
        )
        validate(obj["batch"] == (8 if task == "mmlu" else 16), path)
        for row in obj["items"]:
            key = task, (name[5:] if task == "mmlu" else ""), row[0]
            validate(mode not in buckets[key], f"Duplicate: {key}")
            buckets[key][mode] = row
        if task != "gsm8k":
            for i, metric in enumerate(
                ["acc", "acc_norm"] if task in NORMALIZED else ["acc"]
            ):
                score = sum(r[i + 2] for r in obj["items"]) / obj["count"]
                validate(abs(score - obj["scores"][metric]) < 1e-9, path)
    rows = []
    for (task, subject, idx), pair in sorted(buckets.items()):
        validate(
            set(pair) == set(modes),
            f"Missing counterpart for {task} {subject} {idx}",
        )
        a, b = (pair[m] for m in modes)
        validate(
            a[:2] == b[:2] and len(a) == len(b),
            f"Input mismatch: {task} {subject} {idx}",
        )
        rows.append(
            [
                task,
                subject,
                idx,
                a[1],
                a[2],
                b[2],
                a[3] if len(a) > 3 else "",
                b[3] if len(b) > 3 else "",
                a[4] if len(a) > 4 else "",
                b[4] if len(b) > 4 else "",
            ]
        )
    return rows


def table(headers, rows):
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(headers)
    w.writerows(rows)
    return f.getvalue()


def compact(rows, columns=COLS):
    return gzip.compress(table(columns, rows).encode(), mtime=0)


def unpack(data, columns=COLS):
    reader = csv.reader(io.StringIO(gzip.decompress(data).decode()))
    validate(next(reader) == columns, "Columns do not match")
    return [
        [r[0], r[1], int(r[2]), r[3], *[int(x) if x else "" for x in r[4:]]] for r in reader
    ]


def metric(task, what, rows, start=4):
    n = len(rows)
    v = [(r[start], r[start + 1]) for r in rows]
    validate(n and all(x in [0, 1] for x in chain.from_iterable(v)), (task, what))
    a, b = map(sum, zip(*v))
    drop = sum(1 for x, y in v if x > y)
    gain = sum(1 for x, y in v if x < y)
    validate(a - b == drop - gain, "Paired counts are inconsistent")
    return [
        task,
        what,
        n,
        a,
        b,
        f"{100 * a / n:.4f}",
        f"{100 * b / n:.4f}",
        f"{100 * (b - a) / n:+.4f}",
        drop,
        gain,
    ]


def summarize(rows):
    by_task = defaultdict(list)
    by_subject = defaultdict(list)
    seen = set()
    for r in rows:
        task, subject, index, key = r[:4]
        tag = task, subject, index
        validate(
            tag not in seen
            and len(key) == 64
            and all(c in "0123456789abcdef" for c in key)
            and task in TASKS
            and (bool(subject) == (task == "mmlu")),
            tag,
        )
        seen.add(tag)
        by_task[task].append(r)
        if task == "mmlu":
            by_subject[subject].append(r)
    main = []
    aux = []
    for task, n in TASKS.items():
        v = by_task[task]
        validate(len(v) == n, f"{task} count = {len(v)}, expected {n}")
        main.append(metric(NAMES[task], "strict_match" if task == "gsm8k" else "acc", v))
        if task in NORMALIZED:
            aux.append(metric(NAMES[task], "acc_norm", v, 6))
        if task == "gsm8k":
            aux.append(metric("GSM8K", "flexible_match", v, 6))
            aux.append(metric("GSM8K", "format_match", v, 8))
    validate(len(by_subject) == 57, "MMLU requires 57 subjects")
    for label, group in [
        *by_subject.items(),
        *((t, by_task[t]) for t in TASKS if t != "mmlu"),
    ]:
        validate(sorted(r[2] for r in group) == list(range(len(group))), label)
    breakdown = [metric(sub, "acc", rs) for sub, rs in sorted(by_subject.items())]
    headers = [
        "task",
        "metric",
        "n",
        "bf16_correct",
        "w4a4_correct",
        "bf16_pct",
        "w4a4_pct",
        "delta_pp",
        "bf16_only",
        "w4a4_only",
    ]
    return {
        "scores.csv": table(headers, main),
        "auxiliary.csv": table(headers, aux),
        "mmlu.csv": table(headers, breakdown),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-runs", type=Path, help="Directory with the two sets of model outputs"
    )
    parser.add_argument(
        "--out", type=Path, help="A new directory for the paired scores and tables"
    )
    args = parser.parse_args()
    pairs = (
        compact(read_run(args.from_runs))
        if args.from_runs
        else (DEFAULT / "pairs.csv.gz").read_bytes()
    )
    tables = summarize(unpack(pairs))
    if not args.from_runs:
        for name, text in tables.items():
            validate(
                (DEFAULT / name).read_text(encoding="utf8") == text,
                f"Archived scores differ for {name}",
            )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, t in tables.items():
            (args.out / name).write_text(t, encoding="utf-8")
        (args.out / "pairs.csv.gz").write_bytes(pairs)
    print(tables["scores.csv"] + tables["auxiliary.csv"])


if __name__ == "__main__":
    main()
