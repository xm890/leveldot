"""Single-operand E2M1 ablations for accuracy, keeping the matmul in BF16."""

import torch
from torch.nn import functional as F

from .kernels.int8gemm import e2m1_dequantize, e2m1_quantize
from .linear import G, deq

MODES = ("w4a16", "w16a4")


def qdq(x, clip):
    flat = x.reshape(-1, x.shape[-1])
    codes, scales = e2m1_quantize(flat, clip, G)
    return deq(codes, scales).view_as(x)


class SingleOperand(torch.nn.Module):
    """W4A16 quantizes weights once. W16A4 quantizes every projection input."""

    @torch.no_grad()
    def __init__(self, base, mode):
        super().__init__()
        if mode not in MODES or base.bias is not None or base.weight.dtype != torch.bfloat16:
            raise ValueError("Expected a bias-free BF16 linear and a single-operand mode")
        self.mode = mode
        w = base.weight.detach()
        self.register_buffer("weight", qdq(w, 1.0) if mode == "w4a16" else w)

    def forward(self, x):
        return F.linear(qdq(x, 0.9) if self.mode == "w16a4" else x, self.weight)


@torch.no_grad()
def check_ablation(mode):
    """Verify the operand switches against explicit reconstruction on fixed data."""
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(0)
        src = torch.nn.Linear(4096, 256, bias=False, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(16, 4096, device="cuda", dtype=torch.bfloat16)
        x[0, :G] = 0
        w = src.weight
        test = SingleOperand(src, mode)
        qw = e2m1_dequantize(*e2m1_quantize(w, 1.0, G))
        qa = e2m1_dequantize(*e2m1_quantize(x, 0.9, G))
        assert not torch.equal(qa, x) and not torch.equal(qw, w)
        target = F.linear(x, qw) if mode == "w4a16" else F.linear(qa, w)
        torch.testing.assert_close(test.weight, qw if mode == "w4a16" else w, rtol=0, atol=0)
        torch.testing.assert_close(test(x), target, rtol=0, atol=0)
        print("Independent operand check passed", mode, flush=True)


@torch.no_grad()
def install_ablation(model, mode):
    check_ablation(mode)
    count = 0
    for layer in model.model.layers:
        for parent, names in [
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ]:
            for name in names:
                setattr(parent, name, SingleOperand(getattr(parent, name), mode))
                count += 1
    if count != 224:
        raise ValueError(f"Expected 224 LLaMA-2-7B projections, got {count}")
    print("Patched", count, "projections", mode, flush=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
