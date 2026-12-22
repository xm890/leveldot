"""Groupwise E2M1 quantization and INT8 dot products with BF16 output.

For each K group, INT32 dots are scaled by both FP32 group factors.
The benchmark uses 128 values per group.
"""

import torch
import triton
import triton.language as tl

from .quant import scalar_reciprocal

GROUP = 128


@triton.jit
def _e2m1_codes(
    X,
    C,
    S,
    n_rows,
    K,
    clip,
    inv_top,
    ROWS: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
):
    """One program: ROWS rows x NG groups of G values. Writes int8 codes and FP32 scales."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    gblk = tl.program_id(1) * NG
    r_ok = rows < n_rows
    offs = tl.arange(0, NG * G)
    col = gblk * G + offs
    m = r_ok[:, None] & (col[None, :] < K)
    z = tl.load(X + rows.to(tl.int64)[:, None] * K + col[None, :], mask=m, other=0.0).to(
        tl.float32
    )
    z3 = tl.reshape(z, (ROWS, NG, G))
    amax = tl.max(tl.abs(z3), axis=2)  # (ROWS, NG)
    # eager: amax * clip / 0.75; PyTorch divides by a scalar as a multiply by its FP32 reciprocal
    theta = tl.maximum((amax * clip) * inv_top, 1e-8)
    t3 = theta[:, :, None]
    u = tl.math.div_rn(tl.abs(z3), t3)
    # repo grid, levels=4 (minimum 1/8), steps=2, round half to even
    e = tl.math.floor(tl.math.log2(tl.maximum(u, 0.125)))
    ei = tl.minimum(e.to(tl.int32), 0)
    base = ((ei + 127) << 23).to(tl.float32, bitcast=True)
    inv_base = ((127 - ei) << 23).to(tl.float32, bitcast=True)
    value = tl.minimum((base * tl.math.rint((2 * u) * inv_base)) * 0.5, 1.0)
    value = tl.minimum(value, 0.75)
    sign = (z3 > 0).to(tl.float32) - (z3 < 0).to(tl.float32)
    code = (sign * value * 16.0).to(tl.int8)
    code2 = tl.reshape(code, (ROWS, NG * G))
    tl.store(C + rows.to(tl.int64)[:, None] * K + col[None, :], code2, mask=m)
    ng_total = K // G
    gi = gblk + tl.arange(0, NG)
    tl.store(
        S + rows.to(tl.int64)[:, None] * ng_total + gi[None, :],
        theta * 0.0625,
        mask=r_ok[:, None] & (gi[None, :] < ng_total),
    )


@triton.jit
def _e2m1_codes_rows(X, C, S, K, clip, inv_top, CHUNK: tl.constexpr):
    """One scale per row (group = K, any K): amax pass, then the codes pass."""
    row = tl.program_id(0).to(tl.int64)
    amax = tl.zeros([CHUNK], dtype=tl.float32)
    for start in range(0, K, CHUNK):
        col = start + tl.arange(0, CHUNK)
        amax = tl.maximum(
            amax,
            tl.abs(tl.load(X + row * K + col, mask=col < K, other=0.0).to(tl.float32)),
        )
    theta = tl.maximum((tl.max(amax, axis=0) * clip) * inv_top, 1e-8)
    for start in range(0, K, CHUNK):
        col = start + tl.arange(0, CHUNK)
        z = tl.load(X + row * K + col, mask=col < K, other=0.0).to(tl.float32)
        u = tl.math.div_rn(tl.abs(z), theta)
        e = tl.math.floor(tl.math.log2(tl.maximum(u, 0.125)))
        ei = tl.minimum(e.to(tl.int32), 0)
        base = ((ei + 127) << 23).to(tl.float32, bitcast=True)
        inv_base = ((127 - ei) << 23).to(tl.float32, bitcast=True)
        value = tl.minimum(
            tl.minimum((base * tl.math.rint((2 * u) * inv_base)) * 0.5, 1.0), 0.75
        )
        sign = (z > 0).to(tl.float32) - (z < 0).to(tl.float32)
        tl.store(C + row * K + col, (sign * value * 16.0).to(tl.int8), mask=col < K)
    tl.store(S + row, theta * 0.0625)


def e2m1_quantize(x, clip, group=GROUP):
    """x: (..., K) BF16/FP16/FP32 -> (int8 codes (..., K), FP32 scales (..., K / group)).
    group = 32 or 128 (along K), or group = K for one scale per row."""
    k = x.shape[-1]
    if k <= 0 or group not in (32, 128, k) or k % group:
        raise ValueError("Expected groups of 32, 128, or the full row, dividing K")
    if not x.is_cuda or not x.is_floating_point():
        raise ValueError("Expected a floating-point CUDA tensor")
    z = x.contiguous().view(-1, k)
    codes = torch.empty(z.shape, device=x.device, dtype=torch.int8)
    scales = torch.empty((z.shape[0], k // group), device=x.device, dtype=torch.float32)
    if group == k:
        _e2m1_codes_rows[(z.shape[0],)](
            z, codes, scales, k, clip, scalar_reciprocal(0.75), CHUNK=2048, num_warps=8
        )
    else:
        rows, ng = 4, 512 // group
        _e2m1_codes[(triton.cdiv(z.shape[0], rows), triton.cdiv(k // group, ng))](
            z,
            codes,
            scales,
            z.shape[0],
            k,
            clip,
            scalar_reciprocal(0.75),
            ROWS=rows,
            G=group,
            NG=ng,
            num_warps=4,
        )
    return codes.view(x.shape), scales.view(*x.shape[:-1], k // group)


def e2m1_dequantize(codes, scales, dtype=torch.bfloat16):
    k = codes.shape[-1]
    group = k // scales.shape[-1]
    v = codes.float().view(*codes.shape[:-1], k // group, group) * scales[..., None]
    return v.view(codes.shape).to(dtype)


@triton.autotune(
    configs=[
        triton.Config({"BM": 128, "BN": 128}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 128}, num_warps=4, num_stages=4),
        triton.Config({"BM": 128, "BN": 64}, num_warps=4, num_stages=4),
        triton.Config({"BM": 64, "BN": 128}, num_warps=4, num_stages=4),
        triton.Config({"BM": 256, "BN": 128}, num_warps=8, num_stages=3),
        triton.Config({"BM": 64, "BN": 64}, num_warps=4, num_stages=5),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _gemm_i8_grouped(
    A,
    SA,
    B,
    SB,
    Cp,
    M,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    G: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    # grouped launch order for L2 reuse of B tiles
    width = GROUP_M * num_n
    gid = pid // width
    first_m = gid * GROUP_M
    size_m = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % size_m)
    pid_n = (pid % width) // size_m
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, G)
    m_ok = rm < M
    n_ok = rn < N
    ng = K // G
    a_ptr = A + rm.to(tl.int64)[:, None] * K + rk[None, :]
    b_ptr = B + rn.to(tl.int64)[None, :] * K + rk[:, None]
    sa_ptr = SA + rm.to(tl.int64) * ng
    sb_ptr = SB + rn.to(tl.int64) * ng
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for g in range(0, ng):
        a = tl.load(a_ptr, mask=m_ok[:, None], other=0)
        b = tl.load(b_ptr, mask=n_ok[None, :], other=0)
        p = tl.dot(a, b, out_dtype=tl.int32)
        sa = tl.load(sa_ptr + g, mask=m_ok, other=0.0)
        sb = tl.load(sb_ptr + g, mask=n_ok, other=0.0)
        acc += p.to(tl.float32) * sa[:, None] * sb[None, :]
        a_ptr += G
        b_ptr += G
    c = Cp + rm.to(tl.int64)[:, None] * N + rn[None, :]
    tl.store(c, acc.to(tl.bfloat16), mask=m_ok[:, None] & n_ok[None, :])


def gemm_e2m1(a_codes, a_scales, w_codes, w_scales):
    """(M, K) x (N, K)^T -> (M, N) BF16, both operands E2M1 codes with K-group scales
    (group = K / scales.shape[-1]: 32 or 128 in the Triton kernel, K via cuBLASLt)."""
    m, k = a_codes.shape
    n = w_codes.shape[0]
    group = k // a_scales.shape[-1]
    if group == k:
        return gemm_int8_rowcol(a_codes, a_scales.reshape(-1), w_codes, w_scales.reshape(-1))
    c = torch.empty((m, n), device=a_codes.device, dtype=torch.bfloat16)

    def grid(meta):
        return (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]),)

    _gemm_i8_grouped[grid](
        a_codes, a_scales, w_codes, w_scales, c, m, n, k, G=group, GROUP_M=8
    )
    return c


@triton.jit
def _scale_rows_cols(Cin, SA, SB, Cout, M, N, BM: tl.constexpr, BN: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    msk = (rm < M)[:, None] & (rn < N)[None, :]
    acc = tl.load(Cin + rm.to(tl.int64)[:, None] * N + rn[None, :], mask=msk, other=0)
    sa = tl.load(SA + rm, mask=rm < M, other=0.0)
    sb = tl.load(SB + rn, mask=rn < N, other=0.0)
    tl.store(
        Cout + rm.to(tl.int64)[:, None] * N + rn[None, :],
        (acc.to(tl.float32) * sa[:, None] * sb[None, :]).to(tl.bfloat16),
        mask=msk,
    )


def gemm_int8_rowcol(a_codes, a_scale, w_codes, w_scale):
    """Reference upper bound: one scale per row of A and per row of W (no K groups), so the
    whole K reduction stays in int32 (cuBLASLt via torch._int_mm) with a scaling epilogue."""
    acc = torch._int_mm(a_codes, w_codes.t())
    m, n = acc.shape
    out = torch.empty((m, n), device=acc.device, dtype=torch.bfloat16)
    _scale_rows_cols[(triton.cdiv(m, 64), triton.cdiv(n, 64))](
        acc, a_scale, w_scale, out, m, n, BM=64, BN=64
    )
    return out
