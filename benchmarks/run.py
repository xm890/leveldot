"""Run benchmark modules in isolated Python processes with local inputs."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite",
        choices=["smoke", "check-model", "forward", "projections", "request", "all"],
        default="smoke",
    )
    p.add_argument("--model", type=Path, help="Local LLaMA-2-7B Transformers checkpoint")
    p.add_argument("--tokens", type=Path, help="A local torch.save token tensor")
    p.add_argument("--out", type=Path, help="A new directory for this run")
    args = p.parse_args()
    env = dict(os.environ)
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
    )
    if args.suite != "smoke":
        if (
            not args.model
            or not args.model.is_dir()
            or not args.tokens
            or not args.tokens.is_file()
        ):
            p.error("Provide --model DIR and --tokens FILE for this suite.")
        env.update(
            W4A4_MODEL=str(args.model.resolve()), W4A4_TOKENS=str(args.tokens.resolve())
        )
    if args.suite not in ("smoke", "check-model") and args.out is None:
        p.error("Set --out to a new directory to keep existing runs intact.")
    wd = ROOT
    if args.out:
        wd = args.out.resolve()
        if wd.exists():
            p.error("Output directory exists. Choose a new path.")
        wd.mkdir(parents=True)

    def run(mod, *rest):
        subprocess.run(
            [sys.executable, "-u", "-m", "benchmarks." + mod, *rest],
            env=env,
            cwd=wd,
            check=True,
        )

    if args.suite in ("smoke", "check-model", "all"):
        run("smoke", *(["--model"] if args.suite == "check-model" else []))
    if args.suite in ("forward", "all"):
        for mode in ("bf16", "ref", "opt"):
            run("forward", mode)
        run("logits")
        for mode in ("bf16", "ref", "opt"):
            (wd / (mode + "_logits.pt")).unlink()
    for name in ("projections", "request"):
        if args.suite in (name, "all"):
            run(name)
    if args.out and args.suite not in ("smoke", "check-model"):
        run("report", str(wd), "--save")
        print("Saved to", wd)


if __name__ == "__main__":
    main()
