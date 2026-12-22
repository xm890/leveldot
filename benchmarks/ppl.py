"""Evaluate the base W4A4 or BF16 model on fixed 2048-token test windows."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from .tasks import load_pair


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["w4a4", "bf16"])
    parser.add_argument("dataset", choices=["wikitext2", "c4"])
    parser.add_argument(
        "--model", default=os.getenv("MODEL"), required=not os.getenv("MODEL")
    )
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokens = torch.load(args.tokens, map_location="cpu", weights_only=True)
    windows = {"wikitext2": 166, "c4": 256}[args.dataset]
    assert tokens.shape == (windows, 2048) and tokens.dtype == torch.long
    digest = hashlib.sha256(tokens.contiguous().numpy().tobytes()).hexdigest()
    expected = {
        "wikitext2": "65edb8ed86ac640fc52b4684ac0e8082d7ac5042b30b9d262847c6b4ced7f69d",
        "c4": "1298cde9fa9c3e0ac25177acc2771123e8f53c4e27a4ad784a8ab86999f07530",
    }
    if digest != expected[args.dataset]:
        raise ValueError(f"Unexpected evaluation tokens: {digest}")
    model, _ = load_pair(args.mode, args.model)
    nll = []
    for index, row in enumerate(tokens):
        sequence = row[None].cuda()
        logits = model(sequence, use_cache=False).logits[0, :-1].float()
        nll.append(F.cross_entropy(logits, sequence[0, 1:], reduction="sum").item())
        if (index + 1) % 32 == 0:
            print(args.mode, args.dataset, index + 1, "/", windows, flush=True)
    targets = windows * (tokens.size(1) - 1)
    ppl = math.exp(math.fsum(nll) / targets)
    record = dict(
        model="LLaMA-2-7B",
        mode=args.mode,
        dataset=args.dataset,
        input_sha256=digest,
        windows=windows,
        length=2048,
        targets=targets,
        window_nll=nll,
        ppl=ppl,
        gpu=torch.cuda.get_device_name(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("PPL", args.mode, args.dataset, ppl, flush=True)


if __name__ == "__main__":
    main()
