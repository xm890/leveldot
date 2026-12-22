"""Replay a block on the calibration set, holding the quantized prefix fixed."""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from w4a4.kernels.int8gemm import _gemm_i8_grouped
from w4a4.omni import deploy, prepare

from .calibrate_omni import SHARDS, forward


@torch.no_grad()
def run(layer, inputs, pos):
    return [forward(layer, x, pos) for x in inputs]


def errors(layer, inputs, targets, pos):
    mse, cos = [], []
    for x, t in zip(inputs, targets):
        pred = forward(layer, x, pos).float()
        mse.append((pred - t.float()).square().mean(dim=-1).flatten())
        cos.append(F.cosine_similarity(pred, t.float(), dim=-1).flatten())
    err = torch.cat(mse)
    k = math.ceil(err.numel() / 1000)
    return dict(
        mse=err.mean().item(),
        median_token_mse=err.median().item(),
        p99_token_mse=torch.quantile(err, 0.99).item(),
        top_0_1_pct_error_share=(err.topk(k).values.sum() / err.sum()).item(),
        mean_token_cosine=torch.cat(cos).mean().item(),
    )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=os.getenv("MODEL"))
    p.add_argument("--input", default=os.getenv("CALIB"))
    p.add_argument("--omni-dir", type=Path, default=os.getenv("OMNI_DIR"))
    p.add_argument("--out", type=Path, default=Path("block_check.json"))
    p.add_argument("--block", type=int, default=31, help="One-based block number")
    a = p.parse_args()
    assert 1 <= a.block <= 32
    torch.backends.cuda.matmul.allow_tf32 = False
    _gemm_i8_grouped.configs = _gemm_i8_grouped.configs[:1]
    tokens = torch.load(a.input, map_location="cpu", weights_only=True)
    meta = json.loads((a.omni_dir / "calibration.json").read_text())
    digest = hashlib.sha256(tokens.contiguous().numpy().tobytes()).hexdigest()
    assert digest == meta["input_sha256"] and tokens.shape == (128, 2048)
    model = AutoModelForCausalLM.from_pretrained(
        a.model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    embed = model.model.embed_tokens.cuda()
    teacher = [embed(t.cuda()) for s in range(SHARDS) for t in tokens[s::SHARDS].split(4)]
    embed.cpu()
    student = teacher
    pos = torch.arange(tokens.shape[1], device="cuda")[None]
    for lid in range(a.block):
        layer = model.model.layers[lid].cuda()
        state = load_file(str(a.omni_dir / f"layer-{lid:02d}.safetensors"), device="cuda:0")
        teacher = run(layer, teacher, pos)
        if lid == a.block - 1:
            break
        prepare(layer, lid, state)
        deploy(layer)
        student = run(layer, student, pos)
        model.model.layers[lid] = nn.Identity()
        if (lid + 1) % 5 == 0:
            print(f"Replayed prefix through block {lid + 1}", flush=True)
    result = dict(block=a.block, input_sha256=digest, tokens=tokens.numel(), variants={})
    for name in ("neither", "clip_only", "scale_only", "both"):
        variant = copy.deepcopy(layer)
        scales, clips = prepare(variant, lid, state)
        if name in ("neither", "clip_only"):
            for v in scales:
                v.zero_()
        if name in ("neither", "scale_only"):
            for v in clips:
                v.fill_(30.0)
        deploy(variant)
        result["variants"][name] = errors(variant, student, teacher, pos)
        del variant
    print(result, flush=True)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
