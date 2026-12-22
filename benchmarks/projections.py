"""Batched timing of seven independent projections, using real first-block weights and activations."""

import gc
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from w4a4.kernels.gemv import _decode_nibble, gemv_e2m1
from w4a4.kernels.int8gemm import gemm_e2m1
from w4a4.linear import W4, deq, e2m1_quantize

from .forward import M, graph_call, info, load, save, sync


@triton.jit
def _unpack(P, L, H, SIZE, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    w = tl.load(P + i, mask=i < SIZE, other=0).to(tl.int32)
    tl.store(L + i, _decode_nibble(w & 15).to(tl.int8), mask=i < SIZE)
    tl.store(H + i, _decode_nibble(w >> 4).to(tl.int8), mask=i < SIZE)


@triton.jit
def _unfused_gemv(
    L, H, SW, A, SA, Y, N, K, BN: tl.constexpr, G: tl.constexpr, UNROLL: tl.constexpr
):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    half = tl.arange(0, G // 2)
    ng = K // G
    ix = rn.to(tl.int64)[:, None] * (K // 2) + half[None, :]
    sw_row = SW + rn.to(tl.int64) * ng
    acc = tl.zeros([BN, G // 2], dtype=tl.float32)
    for g0 in range(0, ng, UNROLL):
        for j in tl.static_range(UNROLL):
            g = g0 + j
            lo = tl.load(L + ix + g * (G // 2), mask=(rn < N)[:, None], other=0).to(tl.int32)
            hi = tl.load(H + ix + g * (G // 2), mask=(rn < N)[:, None], other=0).to(tl.int32)
            ae = tl.load(A + g * G + 2 * half).to(tl.int32)
            ao = tl.load(A + g * G + 2 * half + 1).to(tl.int32)
            p = lo * ae[None, :] + hi * ao[None, :]
            sc = tl.load(sw_row + g, mask=rn < N, other=0.0) * tl.load(SA + g)
            acc += p.to(tl.float32) * sc[:, None]
    tl.store(Y + rn, tl.sum(acc, axis=1).to(tl.bfloat16), mask=rn < N)


def split(a, sa, p, s):
    lo = torch.empty_like(p, dtype=torch.int8)
    hi = torch.empty_like(lo)
    n, k = p.shape[0], a.shape[-1]
    y = torch.empty((1, n), device=p.device, dtype=torch.bfloat16)
    _unpack[(triton.cdiv(p.numel(), 1024),)](p, lo, hi, p.numel(), B=1024, num_warps=4)
    unroll = 8
    while (k // 128) % unroll:
        unroll //= 2
    _unfused_gemv[(triton.cdiv(n, 8),)](
        lo, hi, s, a, sa, y, n, k, BN=8, G=128, UNROLL=unroll, num_warps=4
    )
    return y


@torch.no_grad()
def main():
    model, ids = load()
    layer = model.model.layers[0]
    modules = [
        layer.self_attn.q_proj,
        layer.self_attn.k_proj,
        layer.self_attn.v_proj,
        layer.self_attn.o_proj,
        layer.mlp.gate_proj,
        layer.mlp.up_proj,
        layer.mlp.down_proj,
    ]
    activ = []
    hooks = [
        m.register_forward_pre_hook(lambda mod, v: activ.append(v[0].reshape(M, -1)))
        for m in modules
    ]
    layer(model.model.embed_tokens(ids), position_ids=torch.arange(M, device="cuda")[None])
    for h in hooks:
        h.remove()
    assert len(activ) == 7
    del model, layer
    gc.collect()
    torch.cuda.empty_cache()
    weights = [W4(m, "opt") for m in modules]
    results = {}
    for steps in (1, M):
        a = [x[512:513] if steps == 1 else x for x in activ]
        assert all(m.weight.size(1) == v.size(1) for m, v in zip(modules, a))
        c = [e2m1_quantize(v, 0.9, 128) for v in a]

        def run(mode):
            ys = []
            for w, m, x, (ac, sa) in zip(weights, modules, a, c):
                if mode == "bf16":
                    y = m(x)
                elif mode == "ref":
                    y = F.linear(
                        deq(ac, sa), deq(w.p if steps == 1 else w.w, w.s, steps == 1)
                    )
                elif mode == "split":
                    y = split(ac, sa, w.p, w.s)
                elif steps == 1:
                    y = gemv_e2m1(ac, sa, w.p, w.s)
                else:
                    y = gemm_e2m1(ac, sa, w.w, w.s)
                ys.append(y)
            return ys

        modes = ["bf16", "ref", "opt"] + (["split"] if steps == 1 else [])
        funcs = {mode: graph_call(lambda mode=mode: run(mode)) for mode in modes}
        outs = {k: f() for k, f in funcs.items()}
        sync()
        result = {
            "prefill_length_or_decode_batch1": steps,
            "projections": 7,
            "common_activation_encoding_excluded": True,
        }
        result["cosines"] = [
            F.cosine_similarity(x.flatten().float(), y.flatten().float(), dim=0).item()
            for x, y in zip(outs["ref"], outs["opt"])
        ]
        assert min(result["cosines"]) > 0.999
        if steps == 1:
            result["split_fused_exact_match"] = all(
                torch.equal(x, y) for x, y in zip(outs["opt"], outs["split"])
            )
            assert result["split_fused_exact_match"]
        rounds = 9
        count = 100 if steps == 1 else 4
        d = {m: [] for m in modes}
        for r in range(rounds + 2):
            for m in modes[r % len(modes) :] + modes[: r % len(modes)]:
                f = funcs[m]
                b, e = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                b.record()
                for _ in range(count):
                    f()
                e.record()
                e.synchronize()
                if r >= 2:
                    d[m].append(b.elapsed_time(e) / count)
        result.update(
            ms_per_block_raw=d,
            replays_per_round=count,
            ms_per_block={m: median(dt) for m, dt in d.items()},
        )
        info(
            steps,
            result["ms_per_block"],
            result.get("split_fused_exact_match"),
            min(result["cosines"]),
        )
        results["decode" if steps == 1 else "prefill"] = result
        save(Path("ops.json"), results)
        del funcs, outs, f
    info("COMPLETE ops")


if __name__ == "__main__":
    main()
