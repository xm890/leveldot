"""Rebuild the exact LLaMA-2 calibration tensor from WikiText-2 raw v1 train."""

import argparse
import hashlib
import os
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

EXPECTED = "12e74f89a243d6f450fe6a33f6c358ca86d753b591daa317054332461cf435fd"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=os.getenv("MODEL"))
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    corpus = "\n\n".join(pq.read_table(args.train, columns=["text"]).column(0).to_pylist())
    tokens = tok(corpus, return_tensors="pt").input_ids[0]
    windows = list(range(len(tokens) // 2048))
    random.Random(20260919).shuffle(windows)
    out = torch.stack([tokens[2048 * i : 2048 * (i + 1)] for i in windows[:128]])
    digest = hashlib.sha256(out.numpy().tobytes()).hexdigest()
    if digest != EXPECTED:
        raise ValueError(
            f"Calibration mismatch ({digest}), check tokenizer and training split"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.save(out, args.out)
    print("128 windows × 2048 tokens", digest)


if __name__ == "__main__":
    main()
