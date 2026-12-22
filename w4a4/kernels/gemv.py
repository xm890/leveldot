"""Decode GEMV on packed 4-bit E2M1 weights.

The packed representation uses 64 bytes plus one FP32 scale per 128 weights.
Decode two codes per byte, form integer pair products, then scale and combine
in FP32. This order differs from the grouped GEMM reduction.
"""

import torch
import triton
import triton.language as tl

# |code| (= 2 x E2M1 magnitude) -> 3-bit index
_IDX = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 6: 5, 8: 6, 12: 7}


def pack_e2m1(codes):
    """int8 codes in {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}, shape (N, K), K even ->
    uint8 (N, K/2): low nibble = even k, high nibble = odd k; nibble = sign << 3 | index."""
    mag = codes.abs().to(torch.int32)
    lut = torch.full((13,), -1, dtype=torch.int32, device=codes.device)
    for m, i in _IDX.items():
        lut[m] = i
    idx = lut[mag]
    assert (idx >= 0).all()
    nib = (idx | ((codes < 0).to(torch.int32) << 3)).to(torch.uint8)
    return (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()


@triton.jit
def _decode_nibble(n):
    """4-bit E2M1 code -> integer 2 x value. The 8 magnitudes {0,1,2,3,4,6,8,12} are packed
    as nibbles of one 32-bit constant (0xC8643210), so the magnitude is a shift and a mask;
    the sign is applied branch-free as (mag ^ -s) + s.
    The constant is written as its signed int32 value: a literal >= 2**31 is typed uint32,
    which turns -s into a huge unsigned number. The arithmetic shift's sign extension only
    touches bits that the & 15 removes."""
    s = (n >> 3) & 1
    mag = (-932957680 >> ((n & 7) << 2)) & 15  # 0xC8643210 as int32
    return (mag ^ -s) + s


@triton.jit
def _gemv_e2m1(
    W, SW, A, SA, Y, N, K, BN: tl.constexpr, G: tl.constexpr, UNROLL: tl.constexpr
):
    """BN output rows per program; UNROLL groups per iteration (independent loads in
    flight). (A 3-D reshape + reduce over several groups trips a Triton 2.2 layout assert.)"""
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    n_ok = rn < N
    half = tl.arange(0, G // 2)
    ng = K // G
    w_row = W + rn.to(tl.int64)[:, None] * (K // 2) + half[None, :]
    sw_row = SW + rn.to(tl.int64) * ng
    # Elementwise FP32 accumulator, reduced across the row once at the end: a per-group
    # row reduction (warp shuffles every 128 weights) made the kernel slower than FP16.
    acc = tl.zeros([BN, G // 2], dtype=tl.float32)
    for g0 in range(0, ng, UNROLL):
        for j in tl.static_range(UNROLL):
            g = g0 + j
            packed = tl.load(w_row + g * (G // 2), mask=n_ok[:, None], other=0).to(tl.int32)
            lo = _decode_nibble(packed & 15)
            hi = _decode_nibble(packed >> 4)
            a_even = tl.load(A + g * G + 2 * half).to(tl.int32)
            a_odd = tl.load(A + g * G + 2 * half + 1).to(tl.int32)
            p = lo * a_even[None, :] + hi * a_odd[None, :]
            sw = tl.load(sw_row + g, mask=n_ok, other=0.0) * tl.load(SA + g)
            acc += p.to(tl.float32) * sw[:, None]
    tl.store(Y + rn, tl.sum(acc, axis=1).to(tl.bfloat16), mask=n_ok)


def gemv_e2m1(a_codes, a_scales, w_packed, w_scales, bn=8, unroll=8, num_warps=4):
    """a_codes (1, K) int8, a_scales (1, K/G); w_packed (N, K/2) uint8, w_scales (N, K/G)."""
    if a_codes.ndim != 2 or a_codes.shape[0] != 1 or unroll <= 0:
        raise ValueError("GEMV requires one input row and positive unroll")
    k = a_codes.shape[-1]
    n = w_packed.shape[0]
    group = k // a_scales.shape[-1]
    while (k // group) % unroll:
        unroll //= 2
    y = torch.empty((1, n), device=a_codes.device, dtype=torch.bfloat16)
    _gemv_e2m1[(triton.cdiv(n, bn),)](
        w_packed,
        w_scales,
        a_codes,
        a_scales,
        y,
        n,
        k,
        BN=bn,
        G=group,
        UNROLL=unroll,
        num_warps=num_warps,
    )
    return y
