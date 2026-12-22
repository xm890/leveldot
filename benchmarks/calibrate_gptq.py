"""Sequential W4A4 GPTQ calibration, preserving the prior signed Hadamard transform."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from w4a4.gptq import DAMP, MODE, compensate, factor, from_codes, groups
from w4a4.hadamard import BLOCK, SEED, matrix, rotate
from w4a4.kernels.int8gemm import _gemm_i8_grouped
from w4a4.linear import G

from .tasks import save


def relative_error(weight, codes, scales, h):
    w = weight.float()
    diff = w - (codes.float().view(*scales.shape, G) * scales[..., None]).view_as(w)
    return float(((diff @ h) * diff).sum() / ((w @ h) * w).sum())


@torch.no_grad()
def fit_layer(layer, lid, hidden, batch, path):
    # Collect the four distinct input distributions once per layer.
    hs = []
    rotations = []
    handles = []

    def hook(k):
        def capture(mod, args):
            x = rotate(args[0], rotations[k]).flatten(0, 1).float()
            # BF16 inputs are exact in TF32. Accumulate the Gram matrix in FP32.
            torch.backends.cuda.matmul.allow_tf32 = True
            for part in x.split(1024):
                hs[k].add_(part.T @ part)
            torch.backends.cuda.matmul.allow_tf32 = False

        return capture

    for j, (parent, names) in enumerate(groups(layer)):
        first = getattr(parent, names[0])
        k = first.in_features
        hs.append(torch.zeros((k, k), device="cuda", dtype=torch.float32))
        rotations.append(matrix(lid * 4 + j, dtype=torch.bfloat16, device="cuda"))
        handles.append(first.register_forward_pre_hook(hook(j)))
    pos = torch.arange(hidden.size(1), device="cuda")[None]
    for inputs in hidden.split(batch):
        layer(inputs, position_ids=pos, use_cache=False)
    for handle in handles:
        handle.remove()

    tensors = {}
    summary = []
    for j, (parent, names) in enumerate(groups(layer)):
        h = hs[j]
        h.div_(hidden.shape[0] * hidden.shape[1])
        print(
            "factor",
            lid,
            j,
            float(h.diagonal().mean()),
            float(h.diagonal().max()),
            flush=True,
        )
        u = factor(h)
        for name in names:
            w = rotate(getattr(parent, name).weight, rotations[j])
            c, s, n = compensate(w, u)
            before = relative_error(w, n, s, h)
            after = relative_error(w, c, s, h)
            changed = int((c != n).sum())
            summary.append(
                {
                    "name": name,
                    "n_weights": c.numel(),
                    "changed": changed,
                    "before_nmse": before,
                    "after_nmse": after,
                }
            )
            tensors[name + ".codes"] = c.cpu()
            tensors[name + ".scales"] = s.cpu()
            setattr(parent, name, from_codes(rotations[j], c, s))
            del w, n, c, s
        del u
    save_file(tensors, str(path))
    return summary


@torch.no_grad()
def propagate(layer, hidden, batch):
    pos = torch.arange(hidden.size(1), device="cuda")[None]
    for inputs in hidden.split(batch):
        inputs.copy_(layer(inputs, position_ids=pos, use_cache=False)[0])
    if not torch.isfinite(hidden[:, -1]).all():
        raise ValueError("Non-finite calibration activation")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=os.getenv("MODEL"))
    p.add_argument("--calib", type=Path, default=os.getenv("CALIB"))
    p.add_argument("--out", type=Path, default=os.getenv("GPTQ_DIR", "checkpoints/gptq"))
    p.add_argument("--batch", type=int, default=4)
    a = p.parse_args()
    if not a.model or not a.calib:
        p.error("Supply both --model and --calib")
    torch.manual_seed(0)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    _gemm_i8_grouped.configs = _gemm_i8_grouped.configs[:1]
    tokens = torch.load(a.calib, weights_only=True, map_location="cpu").contiguous()
    assert tokens.shape == (128, 2048) and tokens.dtype == torch.long
    digest = hashlib.sha256(tokens.numpy().tobytes()).hexdigest()
    settings = {
        "mode": MODE,
        "seed": SEED,
        "block": BLOCK,
        "group": G,
        "damp": DAMP,
        "calibration_shape": list(tokens.shape),
        "input_sha256": digest,
        "batch": a.batch,
        "static_group_scales": True,
        "act_order": False,
    }
    a.out.mkdir(exist_ok=True, parents=True)
    cfg = a.out / "settings.json"
    if cfg.exists() and json.loads(cfg.read_text()) != settings:
        raise ValueError("Incompatible existing calibration. Use another directory.")
    save(cfg, settings)
    print("Settings", settings, flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).eval()
    model.config.use_cache = False
    hidden = model.model.embed_tokens.cuda()(tokens.cuda())
    model.model.embed_tokens.cpu()
    summaries = []
    start = time.time()
    for lid, layer in enumerate(model.model.layers):
        layer.cuda()
        path = a.out / f"layer-{lid:02d}.safetensors"
        report = path.with_suffix(".json")
        if path.is_file() and report.is_file():
            summary = json.loads(report.read_text())
            ts = load_file(str(path), device="cuda:0")
            for j, (parent, names) in enumerate(groups(layer)):
                r = matrix(lid * 4 + j, dtype=torch.bfloat16, device="cuda")
                for name in names:
                    setattr(
                        parent, name, from_codes(r, ts[name + ".codes"], ts[name + ".scales"])
                    )
            del ts
        else:
            summary = fit_layer(layer, lid, hidden, a.batch, path)
            save(report, summary)
        summaries.append(summary)
        if lid + 1 < len(model.model.layers):
            propagate(layer, hidden, a.batch)
        model.model.layers[lid] = torch.nn.Identity()
        del layer
        torch.cuda.synchronize()
        print(
            "layer",
            lid + 1,
            "elapsed",
            round(time.time() - start, 2),
            "nmse",
            round(sum(t["before_nmse"] for t in summary) / 7, 6),
            round(sum(t["after_nmse"] for t in summary) / 7, 6),
            flush=True,
        )
    assert len(summaries) == 32
    save(a.out / "calibration.json", {**settings, "layers": summaries})
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
