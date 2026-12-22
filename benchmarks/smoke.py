"""Numerical checks on one GPU. No checkpoint is needed for the default run."""

import sys

import torch
from torch.nn import functional as F

from w4a4.kernels.gemv import pack_e2m1
from w4a4.kernels.int8gemm import e2m1_quantize
from w4a4.linear import W4, deq, install, set_mode

from .forward import KV, forward, graph_call, load
from .projections import split


@torch.no_grad()
def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required.")
    torch.manual_seed(42)
    print("Device", torch.cuda.get_device_name())
    # Two exact 128-element groups with different scales and both signs.
    grid = torch.tensor(
        [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
        device="cuda",
        dtype=torch.bfloat16,
    )
    g = grid.repeat(8)
    probe = torch.cat([g, g * 0.25, torch.zeros_like(g)]).view(1, -1)
    c, s = e2m1_quantize(probe, 1.0, 128)
    torch.testing.assert_close(deq(pack_e2m1(c), s, True), probe, rtol=0, atol=0)
    for n, k in ((37, 384), (4096, 4096)):
        base = torch.nn.Linear(k, n, bias=False, device="cuda", dtype=torch.bfloat16)
        q = W4(base, "ref")
        torch.testing.assert_close(deq(q.p, q.s, True), deq(q.w, q.s), rtol=0, atol=0)
        for m in (1, 137 if n == 37 else 2048):
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            q.mode = "ref"
            ref = q(x)
            q.mode = "opt"
            out = q(x)
            replay = graph_call(lambda: q(x))
            torch.testing.assert_close(replay(), out, rtol=0, atol=0)
            a, sa = e2m1_quantize(x, 0.9, 128)
            if m == 1:
                torch.testing.assert_close(split(a, sa, q.p, q.s), out, rtol=0, atol=0)
            score = F.cosine_similarity(
                ref.float().flatten(), out.float().flatten(), dim=0
            ).item()
            if not score > 0.999:
                raise ValueError(f"Insufficient cosine similarity: {score}")
            print(f"M={m} N={n} K={k} cosine={score:.7f} graph=exact")
    if "--model" in sys.argv:
        model, ids = load()
        for mode in ("bf16", "ref", "gemm", "opt"):
            if mode == "ref":
                install(model, mode)
            elif mode != "bf16":
                set_mode(model, mode)
            kv = KV(48)
            pre = forward(model, ids[:, :32], kv)
            dec = forward(model, ids[:, 32:33], kv, kv.pos[32:33])
            if not (torch.isfinite(pre).all() and torch.isfinite(dec).all()):
                raise ValueError("Non-finite logits")
            print(mode, "32 + 1 token check passed")
    print("PASS")


if __name__ == "__main__":
    main()
