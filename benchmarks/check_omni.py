"""Check E2M1 codes, deploy path and surrogate gradients on small tensors."""

import torch

from w4a4.hadamard import matrix
from w4a4.kernels.int8gemm import e2m1_quantize
from w4a4.linear import deq
from w4a4.omni import FakeWeight, Projection, _op


def main():
    torch.manual_seed(100)
    dev = "cuda"
    w = torch.randn(128, 512, device=dev, dtype=torch.bfloat16)
    w[0].zero_()
    d = torch.exp(torch.randn(512, device=dev) * 0.1).requires_grad_()
    a = torch.sigmoid(torch.randn(128, 4, device=dev) + 2).requires_grad_()
    c, s = _op(w, d, a, 1)
    fq = FakeWeight.apply(w, d, a)
    assert torch.equal(deq(c, s), fq)
    v = (w.float() * d).view(128, 4, 128)
    scale = (v.abs().amax(2) * a * (1.0 / 12)).clamp_min(6.25e-10)
    z = v / scale[..., None]
    step = torch.where(z.abs() < 4, 1.0, torch.where(z.abs() < 8, 2.0, 4.0))
    raw = z.clamp(-12.0, 12.0)
    sym = raw + ((raw / step).round() * step - raw).detach()
    ref = (sym * scale[..., None]).reshape_as(w).bfloat16()
    assert torch.equal(ref, fq)
    g = torch.randn_like(w)
    grad1 = torch.autograd.grad(fq, (d, a), g)
    grad2 = torch.autograd.grad(ref, (d, a), g)
    for x, y in zip(grad1, grad2):
        print("gradient relative L2", float((x - y).norm() / y.norm()))
        torch.testing.assert_close(x, y, rtol=3e-4, atol=3e-4)
    unit = torch.ones_like(d)
    c0, s0 = e2m1_quantize(w, 1.0, 128)
    c1, s1 = _op(w, unit, torch.ones_like(a), 1)
    assert torch.equal(c0, c1)
    torch.testing.assert_close(s0, s1, rtol=2e-6, atol=1e-9)
    r = matrix(7, dtype=torch.bfloat16, device=dev)
    linear = torch.nn.Linear(512, 128, bias=False, dtype=w.dtype, device=dev)
    p = Projection(linear, r, torch.nn.Parameter(d.log().detach()))
    p.clip.data.copy_(a.logit())
    x = torch.randn((16, 512), device=dev, dtype=w.dtype)
    with torch.no_grad():
        pre = p(x).float()
        post = p.deploy()(x).float()
        err = float((pre - post).norm() / pre.norm())
        print("deployment relative L2", err)
        assert err < 0.009
    print("OK")


if __name__ == "__main__":
    main()
