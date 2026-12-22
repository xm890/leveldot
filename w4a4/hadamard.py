"""Deterministic signed, normalized block Hadamard rotation before E2M1 coding."""

import torch
from torch import nn

from .ablation import SingleOperand
from .linear import W4

BLOCK = 256
SEED = 2026
MODES = ("w4a4h", "w16a4h")


def matrix(index, *, dtype, device):
    """D @ H / 16. Entries are exactly representable even in BF16."""
    rng = torch.Generator(device="cpu").manual_seed(SEED + index)
    sign = torch.randint(0, 2, (BLOCK, 1), generator=rng, dtype=torch.int32) * 2 - 1
    h = torch.ones((1, 1), dtype=torch.int32)
    while h.size(0) < BLOCK:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return ((sign * h).float() / 16).to(device=device, dtype=dtype)


def rotate(x, r):
    if x.size(-1) % BLOCK:
        raise ValueError("Input channels must be divisible by 256")
    return (x.reshape(-1, BLOCK) @ r).view_as(x)


class RotatedLinear(nn.Module):
    @torch.no_grad()
    def __init__(self, base, r, mode):
        super().__init__()
        if mode not in MODES or base.bias is not None:
            raise ValueError("Expected a supported Hadamard mode and bias-free projection")
        self.register_buffer("rotation", r)
        base.weight.copy_(rotate(base.weight, r))
        self.inner = W4(base, "opt") if mode == "w4a4h" else SingleOperand(base, "w16a4")

    def forward(self, x):
        return self.inner(rotate(x, self.rotation))


@torch.no_grad()
def install_hadamard(model, mode):
    count = 0
    for lid, layer in enumerate(model.model.layers):
        for j, (parent, names) in enumerate(
            (
                (layer.self_attn, ("q_proj", "k_proj", "v_proj")),
                (layer.self_attn, ("o_proj",)),
                (layer.mlp, ("gate_proj", "up_proj")),
                (layer.mlp, ("down_proj",)),
            )
        ):
            w = getattr(parent, names[0]).weight
            r = matrix(4 * lid + j, dtype=w.dtype, device=w.device)
            del w
            for name in names:
                setattr(parent, name, RotatedLinear(getattr(parent, name), r, mode))
                count += 1
    if count != 224:
        raise ValueError(f"Expected 224 linear projections, got {count}")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print("Hadamard", mode, count, "projections; block", BLOCK, "seed", SEED, flush=True)
