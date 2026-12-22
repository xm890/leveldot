"""Static-scale GPTQ in the signed Hadamard basis, with E2M1 integer codes."""

import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors.torch import load_file

from .hadamard import BLOCK, SEED, RotatedLinear, matrix
from .kernels.gemv import pack_e2m1
from .kernels.int8gemm import e2m1_quantize
from .linear import W4, G

MODE = "w4a4hg"
DAMP = 0.01


@triton.jit
def _gptq_block(W, U, S, C, E, start, K: tl.constexpr, B: tl.constexpr):
    # A warp owns a row within one 128-column block. U is upper triangular.
    row = tl.program_id(0)
    cols = tl.arange(0, B)
    pos = row * K + start + cols
    x = tl.load(W + pos)
    scale = tl.load(S + row * (K // B) + start // B)
    err = tl.full((B,), 0.0, tl.float32)
    codes = tl.full((B,), 0.0, tl.float32)
    for i in range(0, B):
        v = tl.sum(tl.where(cols == i, x, 0.0), axis=0)
        # E2M1 x 2: 0, 1, 2, 3, 4, 6, 8, 12. Break ties to even.
        z = tl.math.div_rn(tl.abs(v), scale)
        step = tl.where(z < 4.0, 1.0, tl.where(z < 8.0, 2.0, 4.0))
        mag = tl.minimum(tl.math.rint(z / step) * step, 12.0)
        code = tl.where(v < 0.0, -mag, mag)
        diag = tl.load(U + (start + i) * K + start + i)
        e = tl.math.div_rn(v - code * scale, diag)
        u = tl.load(U + (start + i) * K + start + cols)
        x = x - e * u
        err = tl.where(cols == i, e, err)
        codes = tl.where(cols == i, code, codes)
    tl.store(E + row * B + cols, err)
    tl.store(C + pos, codes.to(tl.int8))


def factor(hessian, damp=DAMP):
    # H = T T^T with upper-triangular T. Then U=T^-1 satisfies U^T U=H^-1.
    # Reverse the axes to obtain T from a single Cholesky factorization.
    if not torch.isfinite(hessian).all():
        raise ValueError("Non-finite input Gram matrix")
    rev = hessian.flip((0, 1)).float()
    rev.diagonal().add_(rev.diagonal().mean() * damp)
    lower, info = torch.linalg.cholesky_ex(rev)
    if info.item():
        print("Using FP64 to factor the damped Gram matrix", flush=True)
        lower = torch.linalg.cholesky(rev.double())
    t = lower.flip((0, 1))
    eye = torch.eye(t.size(0), device=t.device, dtype=t.dtype)
    return torch.linalg.solve_triangular(t, eye, upper=True).float().contiguous()


@torch.no_grad()
def compensate(weight, upper):
    # Freeze the exact FP32 group scales of the original Hadamard baseline.
    nearest, scales = e2m1_quantize(weight, 1.0, G)
    work = weight.float().contiguous().clone()
    n, k = work.shape
    if k % G or upper.shape != (k, k) or not upper.is_contiguous():
        raise ValueError("Expected a contiguous square inverse factor and aligned groups")
    codes = torch.empty_like(nearest)
    errors = torch.empty((n, G), device=work.device, dtype=torch.float32)
    for j in range(0, k, G):
        _gptq_block[(n,)](work, upper, scales, codes, errors, j, K=k, B=G, num_warps=1)
        if j + G < k:
            # Apply the full off-block update, not a block-diagonal approximation.
            work[:, j + G :].addmm_(errors, upper[j : j + G, j + G :], alpha=-1.0)
    if not torch.isfinite(work).all() or not torch.isfinite(errors).all():
        raise RuntimeError("Non-finite GPTQ result")
    return codes, scales, nearest


def groups(layer):
    return (
        (layer.self_attn, ("q_proj", "k_proj", "v_proj")),
        (layer.self_attn, ("o_proj",)),
        (layer.mlp, ("gate_proj", "up_proj")),
        (layer.mlp, ("down_proj",)),
    )


def from_codes(r, codes, scales):
    # Load GPTQ codes directly. Requantizing their reconstructed weights would change scales.
    inner = W4.__new__(W4)
    torch.nn.Module.__init__(inner)
    inner.mode = "opt"
    inner.register_buffer("w", codes)
    inner.register_buffer("s", scales)
    inner.register_buffer("p", pack_e2m1(codes))
    wrapper = RotatedLinear.__new__(RotatedLinear)
    torch.nn.Module.__init__(wrapper)
    wrapper.register_buffer("rotation", r)
    wrapper.inner = inner
    return wrapper


@torch.no_grad()
def install_gptq(model, directory):
    if not directory:
        raise ValueError("Supply --gptq-dir or GPTQ_DIR")
    folder = Path(directory)
    meta = json.loads((folder / "calibration.json").read_text())
    if (meta["mode"], meta["seed"], meta["block"], meta["group"], len(meta["layers"])) != (
        MODE,
        SEED,
        BLOCK,
        G,
        32,
    ):
        raise ValueError("Incompatible calibration checkpoint")
    count = 0
    for lid, layer in enumerate(model.model.layers):
        tensors = load_file(str(folder / f"layer-{lid:02d}.safetensors"), device="cuda:0")
        for j, (parent, names) in enumerate(groups(layer)):
            r = matrix(4 * lid + j, dtype=torch.bfloat16, device="cuda")
            for name in names:
                c, s = tensors[name + ".codes"], tensors[name + ".scales"]
                shape = getattr(parent, name).weight.shape
                if (
                    c.shape != shape
                    or s.shape != (shape[0], shape[1] // G)
                    or c.dtype != torch.int8
                    or s.dtype != torch.float32
                ):
                    raise ValueError(f"Invalid shape or dtype at layer {lid} {name}")
                setattr(parent, name, from_codes(r, c, s))
                count += 1
        del tensors
    assert count == 224
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print("GPTQ checkpoint", count, "projections", flush=True)
