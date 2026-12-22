"""Recompute benchmarks using only the Python standard library, no GPU or model files."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

DEFAULT = Path(__file__).resolve().parents[1] / "results" / "rtx3090"
MODES = ("bf16", "ref", "opt")
PATHS = ("eager", "graph")
VARIANTS = ("bf16", "ref", "gemm", "both")


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def validated(values, n):
    if len(values) != n or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError(f"Expected {n} positive, finite latencies")
    return median(values)


def measurements(folder):
    data = {}
    hashes = set()
    if any((folder / (m + ".json")).exists() for m in MODES):
        runs = {m: read(folder, m + ".json") for m in MODES}
        for mode, r in runs.items():
            hashes.add(r["input_sha256"])
            if (r["mode"], r["batch"], r["prefill"], r["prompt"], r["steps"]) != (
                mode,
                1,
                2048,
                512,
                128,
            ):
                raise ValueError("Unexpected forward settings")
        for path in PATHS:
            for stage, key, multiplier, count in [
                ("prefill", "prefill_ms", 2048000, 7),
                ("decode", "decode_ms_per_token", 1000, 3 if path == "eager" else 5),
            ]:
                data[(path, stage)] = {
                    m: multiplier / validated(r[path][key], count) for m, r in runs.items()
                }
    if (folder / "e2e.json").exists():
        req = read(folder, "e2e.json")
        hashes.add(req["input_sha256"])
        if (req["batch"], req["prompt"], req["new_tokens"]) != (1, 2048, 128):
            raise ValueError("Unexpected request settings")
        for path in PATHS:
            data[(path, "request")] = {
                m: validated([r["wall_ms"] for r in req["trials"][path][m]], 3) / 1000
                for m in VARIANTS
            }
    if (folder / "ops.json").exists():
        ops = read(folder, "ops.json")
        if not ops["decode"]["split_fused_exact_match"]:
            raise ValueError("Split and fused GEMV differ")
        for stage in ("prefill", "decode"):
            data[("projections", stage)] = {
                m: validated(seq, 9) for m, seq in ops[stage]["ms_per_block_raw"].items()
            }
    if len(hashes) > 1:
        raise ValueError("Conflicting token inputs in this folder")
    if not data:
        raise ValueError("No raw measurements found")
    return data


def render(data):
    lines = ["# LLaMA-2-7B · Batch 1", ""]
    for path in PATHS:
        if (path, "prefill") not in data and (path, "request") not in data:
            continue
        lines += ["## " + ("CUDA Graph" if path == "graph" else "Eager"), ""]
        if (path, "prefill") in data:
            lines += [
                "| Forward (tokens/s) | BF16 | W4A4 explicit | W4A4 optimized | vs BF16 | vs explicit |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for stage in ("prefill", "decode"):
                v = data[(path, stage)]
                lines.append(
                    f"| {stage.title()} | {v['bf16']:,.2f} | {v['ref']:,.2f} | {v['opt']:,.2f} | {v['opt'] / v['bf16']:.2f}× | {v['opt'] / v['ref']:.2f}× |"
                )
            lines.append("")
        if (path, "request") in data:
            v = data[(path, "request")]
            lines += [
                "| Request · 2,048 in / 128 out | Median (s) | Output tokens/s | vs BF16 | vs explicit |",
                "|---|---:|---:|---:|---:|",
            ]
            for mode, label in zip(
                VARIANTS,
                (
                    "BF16",
                    "W4A4 explicit",
                    "W4A4 grouped GEMM",
                    "W4A4 grouped GEMM + fused GEMV",
                ),
            ):
                t = v[mode]
                lines.append(
                    f"| {label} | {t:.3f} | {128 / t:.2f} | {v['bf16'] / t:.3f}× | {v['ref'] / t:.3f}× |"
                )
            lines.append("")
    if ("projections", "decode") in data:
        lines += [
            "## Seven first-layer projections · CUDA Graph",
            "",
            "| Stage (ms) | BF16 | W4A4 explicit | W4A4 optimized | vs BF16 |",
            "|---|---:|---:|---:|---:|",
        ]
        for stage in ("prefill", "decode"):
            v = data[("projections", stage)]
            lines.append(
                f"| {stage.title()} | {v['bf16']:.4f} | {v['ref']:.4f} | {v['opt']:.4f} | {v['bf16'] / v['opt']:.2f}× |"
            )
        lines += [
            "",
            f"Split vs fused GEMV · {v['split']:.4f} ms / {v['opt']:.4f} ms = **{v['split'] / v['opt']:.2f}×**.",
        ]
    return "\n".join(lines).strip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument(
        "--save", action="store_true", help="Write REPORT.md and, for requests, trials.csv"
    )
    args = parser.parse_args()
    data = measurements(args.folder)
    report = render(data)
    print(report, end="")
    if args.save:
        (args.folder / "REPORT.md").write_text(report, encoding="utf-8")
        if ("graph", "request") in data:
            req = read(args.folder, "e2e.json")["trials"]
            rows = [
                dict(mode=p, variant=m, **r)
                for p in PATHS
                for m in VARIANTS
                for r in req[p][m]
            ]
            with (args.folder / "trials.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
