"""Paired downstream deltas for E2M1 OmniQuant vs GPTQ with identical self-data."""

import argparse
import json
import math
from pathlib import Path

from .downstream_report import compact, unpack, validate
from .gptq_report import COLUMNS, read_runs
from .self_report import DEST as GPTQ
from .self_report import references, tables, validate_protocol

DEST = GPTQ.parent / "omni"
MODE = "w4a4ho"
HEADER = [
    "task",
    "metric",
    "n",
    "bf16_correct",
    "w4a4_correct",
    "hadamard_correct",
    "self_gptq_correct",
    "omni_correct",
    "bf16_pct",
    "w4a4_pct",
    "hadamard_pct",
    "self_gptq_pct",
    "omni_pct",
    "vs_gptq_pp",
    "vs_hadamard_pp",
    "gap_to_bf16_pp",
    "wrong_to_right",
    "right_to_wrong",
    "lo95_pp",
    "hi95_pp",
]


def check_protocol(meta, shape):
    baseline = json.loads((GPTQ / "calibration.json").read_text())
    gen = json.loads((GPTQ / "generator.json").read_text())
    validate_protocol(baseline, gen)
    validate(
        meta["input_sha256"] == baseline["input_sha256"], "Self-calibration tokens changed"
    )
    validate(meta["model"] == gen["model"] and meta["mode"] == MODE, "Model or mode")
    for key in ["group", "seed", "block"]:
        validate(meta[key] == baseline[key], key)
    validate([meta["samples"], meta["seqlen"]] == gen["shape"], "Token dimensions")
    validate(
        meta["activation_clip"] == 0.9 and len(meta["layers"]) == 32, "Projection settings"
    )
    validate(
        meta["epochs"] == 10
        and meta["steps_per_epoch"] == 6
        and meta["let_lr"] == 0.005
        and meta["lwc_lr"] == 0.01,
        "Optimizer settings",
    )
    for i, layer in enumerate(meta["layers"]):
        validate(
            layer["layer"] == i and len(layer["epoch_mse"]) == meta["epochs"],
            "Calibration history",
        )
        losses = [*layer["epoch_mse"], layer["initial_fake_mse"], layer["deployed_mse"]]
        validate(all(0 <= x and math.isfinite(x) for x in losses), "Reconstruction MSE")
        validate(
            0 < layer["clip_mean"] < 1 and 0 < layer["scale_min"] <= layer["scale_max"] < 5,
            "Calibration bounds",
        )
    ref = json.loads((GPTQ / "shape.json").read_text())
    validate(
        shape["mode"] == MODE and shape["prompt_sha256"] == ref["prompt_sha256"],
        "Shape inputs",
    )
    for key in ("no_cache", "changed_pad_token"):
        validate(shape[key]["logits_equal"], key)


def compare(packed):
    base, rotated, _ = references()
    previous = unpack((GPTQ / "answers.csv.gz").read_bytes(), COLUMNS)
    current = unpack(packed, COLUMNS)
    return tables(base, rotated, previous, current, header=HEADER)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-runs", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if any(vars(a).values()) and not all(vars(a).values()):
        p.error("Provide --from-runs, --checkpoint and --out together")
    meta = json.loads(((a.checkpoint or DEST) / "calibration.json").read_text())
    shape_path = (
        a.from_runs / "checks" / f"{MODE}.json" if a.from_runs else DEST / "shape.json"
    )
    shape = json.loads(shape_path.read_text())
    check_protocol(meta, shape)
    packed = (
        compact(read_runs(a.from_runs, MODE), COLUMNS)
        if a.from_runs
        else (DEST / "answers.csv.gz").read_bytes()
    )
    result = compare(packed)
    if a.out:
        a.out.mkdir(exist_ok=False, parents=True)
        (a.out / "answers.csv.gz").write_bytes(packed)
        for k, v in [("calibration.json", meta), ("shape.json", shape)]:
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
