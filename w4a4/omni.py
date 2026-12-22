"""OmniQuant-style shared channel scales and symmetric clipping for E2M1."""

import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .ablation import qdq
from .gptq import from_codes, groups
from .hadamard import BLOCK, SEED, matrix, rotate
from .linear import G

MODE = "w4a4ho"


@triton.jit
def _weight(
    W,
    D,
    A,
    OUT,
    CODES,
    SCALES,
    GO,
    DD,
    DA,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    GROUP: tl.constexpr,
    OP: tl.constexpr,
):
    # One tile comprises ROWS groups with the same input channels.
    tile = tl.program_id(0)
    row = tile // (K // GROUP) * ROWS + tl.arange(0, ROWS)
    col = tile % (K // GROUP) * GROUP + tl.arange(0, GROUP)
    idx = row[:, None] * K + col[None, :]
    ai = row * (K // GROUP) + tile % (K // GROUP)
    w = tl.load(W + idx).to(tl.float32)
    d = tl.load(D + col)
    alpha = tl.load(A + ai)
    v = w * d[None, :]
    mx = tl.max(tl.abs(v), axis=1)
    scale = tl.maximum((mx * alpha) * (1.0 / 12.0), 6.25e-10)
    z = tl.math.div_rn(v, scale[:, None])
    az = tl.abs(z)
    step = tl.where(az < 4.0, 1.0, tl.where(az < 8.0, 2.0, 4.0))
    c = tl.maximum(-12.0, tl.minimum(12.0, tl.math.rint(z / step) * step))
    if OP == 0:
        tl.store(OUT + idx, (c * scale[:, None]).to(tl.bfloat16))
    elif OP == 1:
        tl.store(CODES + idx, c.to(tl.int8))
        tl.store(SCALES + ai, scale)
    else:
        # STE through rounding only. Derivatives include the clipping limits
        # and the dependence of the group maximum on the learned channel scales.
        grad = tl.load(GO + idx).to(tl.float32)
        inside = tl.where(az <= 12.0, grad, 0.0)
        gs = tl.sum(grad * c - inside * z, axis=1)
        gs = tl.where(mx * alpha > 7.5e-9, gs * (1.0 / 12.0), 0.0)
        tl.store(DA + ai, gs * mx)
        maxima = tl.abs(v) == mx[:, None]
        tie = tl.sum(maxima.to(tl.float32), axis=1)
        sign = tl.where(v < 0.0, -1.0, 1.0)
        gv = inside + tl.where(maxima, sign * (gs * alpha / tie)[:, None], 0.0)
        tl.store(DD + (tile // (K // GROUP)) * K + col, tl.sum(gv * w, axis=0))


def _op(w, d, a, op, go=None):
    n, k = w.shape
    assert (
        w.is_contiguous()
        and n % 8 == 0
        and k % G == 0
        and a.shape == (n, k // G)
        and d.shape == (k,)
    )
    grid = (n * k // (8 * G),)
    out = c = s = dd = da = None
    if op == 0:
        out = torch.empty_like(w)
    elif op == 1:
        c = torch.empty_like(w, dtype=torch.int8)
        s = torch.empty_like(a)
    else:
        dd = torch.empty((n // 8, k), device=w.device, dtype=torch.float32)
        da = torch.empty_like(a)
        go = go.contiguous()
    _weight[grid](w, d, a, out, c, s, go, dd, da, K=k, ROWS=8, GROUP=G, OP=op, num_warps=4)
    if op == 0:
        return out
    if op == 1:
        return c, s
    return dd.sum(0), da


class FakeWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, d, a):
        ctx.save_for_backward(w, d, a)
        return _op(w, d, a, 0)

    @staticmethod
    def backward(ctx, g):
        dd, da = _op(*ctx.saved_tensors, 2, g)
        return None, dd, da


class ActivationSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return qdq(x, 0.9)

    @staticmethod
    def backward(ctx, g):
        return g


class Projection(nn.Module):
    def __init__(self, base, r, log_d):
        super().__init__()
        self.register_buffer("rotation", r)
        self.register_buffer("rotated", rotate(base.weight.detach(), r).contiguous())
        self.log_d = log_d
        self.clip = nn.Parameter(
            torch.full((base.out_features, base.in_features // G), 3.0, device=r.device)
        )

    def forward(self, x):
        d = self.log_d.exp()
        y = rotate(x, self.rotation) * d.reciprocal().to(x.dtype)
        weight = FakeWeight.apply(self.rotated, d, self.clip.sigmoid())
        return F.linear(ActivationSTE.apply(y), weight)

    @torch.no_grad()
    def deploy(self):
        d = self.log_d.exp()
        c, s = _op(self.rotated, d, self.clip.sigmoid(), 1)
        return Deployed(self.rotation, d.reciprocal().bfloat16(), c, s)


class Deployed(nn.Module):
    def __init__(self, r, inv, c, s):
        super().__init__()
        self.register_buffer("rotation", r)
        self.register_buffer("inverse", inv)
        self.inner = from_codes(r, c, s).inner

    def forward(self, x):
        return self.inner(rotate(x, self.rotation) * self.inverse)


def prepare(layer, lid, state=None):
    let = []
    lwc = []
    for j, (parent, names) in enumerate(groups(layer)):
        r = matrix(4 * lid + j, dtype=torch.bfloat16, device="cuda")
        width = getattr(parent, names[0]).in_features
        d = nn.Parameter(torch.zeros(width, device="cuda"))
        if state is not None:
            d.data.copy_(state[f"log_d.{j}"])
        let.append(d)
        for name in names:
            p = Projection(getattr(parent, name), r, d)
            if state is not None:
                p.clip.data.copy_(state[f"clip.{name}"])
            lwc.append(p.clip)
            setattr(parent, name, p)
    return let, lwc


@torch.no_grad()
def parameters(layer):
    params = {}
    for i, (parent, names) in enumerate(groups(layer)):
        params[f"log_d.{i}"] = getattr(parent, names[0]).log_d.detach()
        for n in names:
            params[f"clip.{n}"] = getattr(parent, n).clip.detach()
    return params


@torch.no_grad()
def deploy(layer):
    for parent, names in groups(layer):
        for name in names:
            setattr(parent, name, getattr(parent, name).deploy())


@torch.no_grad()
def install_omni(model, path):
    if not path:
        raise ValueError("Set OMNI_DIR or pass --omni-dir")
    directory = Path(path)
    meta = json.loads((directory / "calibration.json").read_text())
    if not (
        meta["mode"] == MODE
        and meta["group"] == G
        and meta["seed"] == SEED
        and meta["block"] == BLOCK
        and len(meta["layers"]) == len(model.model.layers) == 32
    ):
        raise ValueError("Unexpected calibration settings")
    for lid, layer in enumerate(model.model.layers):
        params = load_file(str(directory / f"layer-{lid:02d}.safetensors"), device="cuda:0")
        prepare(layer, lid, params)
        deploy(layer)
    torch.cuda.empty_cache()
    print("Loaded 224 OmniQuant-adapted E2M1 projections", flush=True)
