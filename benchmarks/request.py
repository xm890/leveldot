"""Single-request decode test. Each call includes the prefill, greedy next-token selection, and 127 more autoregressive steps."""

import gc
import hashlib
import time
from pathlib import Path

import torch

from w4a4.linear import install, set_mode

from .forward import KV, forward, gpu, graph_call, info, load, save, sync

P = 2048
N = 128


def sha(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def benchmark(model, ids, names, data):
    cache = KV(P + N)
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    token = torch.zeros((1, 1), device="cuda", dtype=torch.long)

    def prefill():
        pos.fill_(P)
        lg = forward(model, ids, cache)
        token.copy_(lg.argmax(dim=-1))
        return token

    def decode():
        lg = forward(model, token, cache, pos)
        token.copy_(lg.argmax(dim=-1))
        pos.add_(1)
        return token

    def trial(f, g, n):
        begin = torch.cuda.Event(enable_timing=True)
        mid = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for event in (begin, mid, end):
            event.record()
        sync()
        t0 = time.perf_counter()
        begin.record()
        f()
        mid.record()
        for _ in range(n - 1):
            g()
        end.record()
        sync()
        dt = 1000 * (time.perf_counter() - t0)
        assert pos.item() == P + n - 1
        return dict(
            wall_ms=dt,
            prefill_stream_ms=begin.elapsed_time(mid),
            decode_stream_ms=mid.elapsed_time(end),
            stream_ms=begin.elapsed_time(end),
            last_token_digest=sha(token),
            output_tokens_s=n * 1000 / dt,
        )

    graphs = {}
    for name in names:
        if name != "bf16":
            set_mode(model, name)
        trial(prefill, decode, 5)
        f = graph_call(prefill)
        f()
        g = graph_call(decode)
        trial(f, g, 6)
        graphs[name] = (f, g)
        info("ready", name, gpu())
    for key, rounds in [("eager", 3), ("graph", 3)]:
        for r in range(rounds):
            for name in names[r % len(names) :] + names[: r % len(names)]:
                if name != "bf16":
                    set_mode(model, name)
                f, g = (prefill, decode) if key == "eager" else graphs[name]
                record = trial(f, g, N)
                record["gpu"] = gpu()
                record["run"] = r + 1
                data["trials"][key][name].append(record)
                save(Path("e2e.json"), data)
                info(
                    key,
                    r + 1,
                    name,
                    *[
                        round(record[k], 2)
                        for k in [
                            "wall_ms",
                            "prefill_stream_ms",
                            "decode_stream_ms",
                            "output_tokens_s",
                        ]
                    ],
                )
    sync()


@torch.no_grad()
def run():
    names = ["bf16", "ref", "gemm", "both"]
    info("loading", gpu())
    model, ids = load()
    assert ids.shape == (1, P)
    data = {
        "model": "LLaMA-2-7B",
        "prompt": P,
        "new_tokens": N,
        "batch": 1,
        "input_sha256": sha(ids),
        "decoding": "greedy, 1+127 steps, ignore EOS, static cache, SDPA, first provided block, GPU-resident IDs",
        "gpu_initial": gpu(),
        "trials": {k: {n: [] for n in names} for k in ["eager", "graph"]},
    }
    info("loaded", gpu())
    benchmark(model, ids, ["bf16"], data)
    gc.collect()
    torch.cuda.empty_cache()
    install(model, "ref")
    benchmark(model, ids, names[1:], data)
    info("COMPLETE requests")


if __name__ == "__main__":
    run()
