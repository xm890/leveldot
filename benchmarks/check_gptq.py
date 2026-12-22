"""Compare the GPTQ kernel against an explicit unblocked E2M1 reference."""

import json

import torch

from w4a4.gptq import DAMP, compensate, factor


@torch.no_grad()
def main():
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    w = torch.randn(96, 512, device="cuda", dtype=torch.bfloat16)
    w[0, :] = 0
    x = torch.randn(1024, 512, device="cuda")
    x[:, 256:] += x[:, :256] * 1.5
    h = x.T @ x / x.size(0)
    u = factor(h)
    damped = h.clone()
    damped.diagonal().add_(DAMP * h.diagonal().mean())
    inv = torch.linalg.inv(damped.double()).float()
    factor_error = float((u.T @ u - inv).norm() / inv.norm())
    assert factor_error < 1e-4
    c, s, n = compensate(w, u)
    ci, si, ni = compensate(w, torch.eye(512, device="cuda"))
    assert torch.equal(ci, ni) and torch.equal(si, s)
    ref = w.float().clone()
    q = torch.empty_like(c)
    for i in range(w.size(1)):
        v = ref[:, i].clone()
        vscale = s[:, i // 128]
        a = v.abs() / vscale
        step = torch.where(a < 4, 1.0, torch.where(a < 8, 2.0, 4.0))
        code = v.sign() * (torch.round(a / step) * step).clamp(max=12.0)
        q[:, i] = code
        delta = (v - code * vscale) / u[i, i]
        ref[:, i:] -= delta[:, None] * u[i, i:]
    match = float((c == q).float().mean())

    def loss(z):
        e = w.float() - z.float() * s.repeat_interleave(128, dim=1)
        return float((x @ e.T).square().mean())

    before, after, reference = map(loss, (n, c, q))
    print(
        json.dumps(
            {
                "factor_relative_error": factor_error,
                "identity_matches_nearest": True,
                "reference_code_match": match,
                "nearest_mse": before,
                "blocked_mse": after,
                "reference_mse": reference,
            }
        ),
        flush=True,
    )
    assert after < before and match > 0.999 and abs(after - reference) < reference * 0.002


if __name__ == "__main__":
    main()
