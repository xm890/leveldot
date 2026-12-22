"""Only swap seven projections per layer. The rest of LLaMA remains BF16."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from .kernels.gemv import _decode_nibble, gemv_e2m1, pack_e2m1
from .kernels.int8gemm import e2m1_quantize, gemm_e2m1

G = 128


@triton.jit
def _deq(C, S, Y, L, PACKED: tl.constexpr, BLOCK: tl.constexpr):
    # One pass to materialize the BF16 operand, without slow high-level indexing.
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if PACKED:
        w = tl.load(C + j, mask=j < L, other=0).to(tl.int32)
        sc = tl.load(S + j // 64, mask=j < L, other=0.0)
        lo = _decode_nibble(w & 15).to(tl.float32)
        hi = _decode_nibble(w >> 4).to(tl.float32)
        tl.store(Y + 2 * j, (lo * sc).to(tl.bfloat16), mask=j < L)
        tl.store(Y + 2 * j + 1, (hi * sc).to(tl.bfloat16), mask=j < L)
    else:
        u = tl.load(C + j, mask=j < L, other=0).to(tl.float32)
        sc = tl.load(S + j // 128, mask=j < L, other=0.0)
        tl.store(Y + j, (u * sc).to(tl.bfloat16), mask=j < L)


def deq(c, s, packed=False):
    y = torch.empty(
        (c.shape[0], c.shape[1] * (2 if packed else 1)),
        dtype=torch.bfloat16,
        device=c.device,
    )
    n = c.numel()
    _deq[(triton.cdiv(n, 1024),)](c, s, y, n, PACKED=packed, BLOCK=1024, num_warps=4)
    return y


class W4(torch.nn.Module):
    @torch.no_grad()
    def __init__(self, base, mode):
        super().__init__()
        if (
            base.bias is not None
            or base.in_features % G
            or mode not in ("ref", "gemm", "opt")
        ):
            raise ValueError(
                "Expected a bias-free linear layer with K divisible by 128 and mode ref, gemm or opt"
            )
        self.mode = mode
        codes, scales = e2m1_quantize(base.weight, 1.0, G)
        self.register_buffer("w", codes)
        self.register_buffer("s", scales)
        self.register_buffer("p", pack_e2m1(codes))

    def forward(self, x):
        a, sa = e2m1_quantize(x.reshape(-1, x.shape[-1]), 0.9, G)
        dec = a.shape[0] == 1
        if self.mode == "opt" or (self.mode == "gemm" and not dec):
            z = gemv_e2m1(a, sa, self.p, self.s) if dec else gemm_e2m1(a, sa, self.w, self.s)
        else:
            z = F.linear(deq(a, sa), deq(self.p if dec else self.w, self.s, dec))
        return z.view(*x.shape[:-1], -1)


def set_mode(model, mode):
    if mode not in ("ref", "gemm", "opt"):
        raise ValueError(mode)
    for layer in model.modules():
        if isinstance(layer, W4):
            layer.mode = mode


def install(model, mode):
    count = 0
    for layer in model.model.layers:
        for parent, names in [
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ]:
            for name in names:
                setattr(parent, name, W4(getattr(parent, name), mode))
                count += 1
    assert count == 224
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
