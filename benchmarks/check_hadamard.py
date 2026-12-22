"""Check rotation equivalence before quantization on real LLaMA-2 projections."""

import argparse
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from w4a4.hadamard import BLOCK, SEED, RotatedLinear, matrix, rotate
from w4a4.kernels.int8gemm import _gemm_i8_grouped, e2m1_dequantize, e2m1_quantize

from .tasks import load_pair


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=os.getenv("MODEL"))
    p.add_argument("--out", type=Path, default=Path("out/checks/rotation.json"))
    a = p.parse_args()
    model, tok = load_pair("bf16", a.model)
    torch.backends.cuda.matmul.allow_tf32 = False
    _gemm_i8_grouped.configs = _gemm_i8_grouped.configs[:1]
    ids = tok(
        "Check the precision of every attention and feed-forward projection before quantization.",
        return_tensors="pt",
    ).input_ids.cuda()
    layer = model.model.layers[0]
    states = {}

    def capture(name):
        def hook(_mod, args):
            states[name] = args[0].detach()

        return hook

    linears = [
        (name, mod) for name, mod in layer.named_modules() if isinstance(mod, torch.nn.Linear)
    ]
    handles = [m.register_forward_pre_hook(capture(name)) for name, m in linears]
    model(ids, use_cache=False)
    for h in handles:
        h.remove()
    result = {"block": BLOCK, "seed": SEED, "layer": 0, "tokens": ids.numel(), "checks": []}
    eye = torch.eye(BLOCK, device="cuda")
    for i in range(128):
        r = matrix(i, device="cuda", dtype=torch.float32)
        assert torch.equal(r @ r.T, eye)
    for name, mod in linears:
        group = {
            "q_proj": 0,
            "k_proj": 0,
            "v_proj": 0,
            "o_proj": 1,
            "gate_proj": 2,
            "up_proj": 2,
            "down_proj": 3,
        }[name.split(".")[-1]]
        x = states[name]
        r = matrix(group, dtype=x.dtype, device=x.device)
        w = mod.weight

        def error(x, w, r):
            ref = F.linear(x, w).float()
            test = F.linear(rotate(x, r), rotate(w, r)).float()
            return ((test - ref).norm() / ref.norm()).item()

        fp = error(x.float(), w.float(), r.float())
        bf = error(x, w, r)
        assert fp < 1e-5 and bf < 0.02, (name, fp, bf)
        old = w.clone()
        ar = rotate(x, r)
        wr = rotate(old, r)
        ref_a = e2m1_dequantize(*e2m1_quantize(ar, 0.9))
        for mode in ("w16a4h", "w4a4h"):
            mod.weight.copy_(old)
            z = RotatedLinear(mod, r, mode)
            out = z(x)
            if mode == "w16a4h":
                torch.testing.assert_close(out, F.linear(ref_a, wr), atol=0, rtol=0)
            else:
                c, s = e2m1_quantize(wr, 1.0)
                assert torch.equal(z.inner.w, c) and torch.equal(z.inner.s, s)
                torch.testing.assert_close(out, z.inner(ar), atol=0, rtol=0)
            assert out.isfinite().all()
            del z
        mod.weight.copy_(old)
        row = {
            "projection": name,
            "input_width": x.size(-1),
            "fp32_relative_l2": fp,
            "bf16_relative_l2": bf,
        }
        result["checks"].append(row)
        print(row, flush=True)
    assert len(result["checks"]) == 7
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
