"""Measure prefill and teacher-forced decode independently on LLaMA-2-7B."""

import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
import triton
from transformers import AutoModelForCausalLM

B = 1
P = 512
G = 128
M = 2048


def info(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def gpu():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
            "--query-gpu=name,temperature.gpu,clocks.sm,power.draw,memory.used,utilization.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def sync():
    torch.cuda.synchronize()


def elapsed(fn):
    sync()
    t = time.perf_counter()
    out = fn()
    sync()
    return (time.perf_counter() - t) * 1000, out


def median(xs):
    return statistics.median(xs)


def save(path, x):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False))
    tmp.replace(path)


class KV:
    def __init__(self, n):
        self.n = n
        self.mem = torch.zeros((32, 2, 1, 32, n, 128), dtype=torch.bfloat16, device="cuda")
        self.pos = torch.arange(n, device="cuda")

    def update(self, k, v, i, kw):
        ck, cv = self.mem[i].unbind(0)
        if k.shape[2] > 1:
            ck[:, :, : k.shape[2]].copy_(k)
            cv[:, :, : v.shape[2]].copy_(v)
            return k, v
        idx = kw["cache_position"]
        ck.index_copy_(2, idx, k)
        cv.index_copy_(2, idx, v)
        return ck, cv


def forward(model, tokens, cache, idx=None):
    x = model.model.embed_tokens(tokens)
    if idx is None:
        idx = cache.pos[: tokens.size(1)]
        mask = None
    else:
        mask = (
            torch.zeros(cache.n, device=x.device, dtype=x.dtype)
            .masked_fill_(cache.pos > idx, float("-inf"))
            .view(1, 1, 1, -1)
        )
    pos = idx.view(1, -1)
    for layer in model.model.layers:
        x = layer(
            x,
            attention_mask=mask,
            position_ids=pos,
            past_key_value=cache,
            use_cache=True,
            cache_position=idx,
        )[0]
    return model.lm_head(model.model.norm(x[:, -1:])).float()


def load():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        os.environ["W4A4_MODEL"],
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        low_cpu_mem_usage=True,
    ).eval()
    cfg = model.config
    if (
        cfg.model_type,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.hidden_size,
        cfg.intermediate_size,
    ) != ("llama", 32, 32, 32, 4096, 11008):
        raise ValueError("This benchmark requires a LLaMA-2-7B checkpoint")
    tokens = torch.load(os.environ["W4A4_TOKENS"], map_location="cpu", weights_only=True)
    if (
        not isinstance(tokens, torch.Tensor)
        or tokens.ndim != 2
        or tokens.shape[0] < 1
        or tokens.shape[1] < M
        or tokens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "Expected a torch.save integer tensor [1, at least 2048] in --tokens"
        )
    tokens = tokens[:1, :M].long().contiguous()
    if tokens.min() < 0 or tokens.max() >= cfg.vocab_size:
        raise ValueError("Token ID is outside the checkpoint vocabulary")
    tokens = tokens.cuda()
    return model, tokens


def graph_call(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    sync()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()

    def replay():
        g.replay()
        return out

    return replay


def test(model, ids, mode, nd=3):
    path = Path(mode + ".json")
    metadata = {
        "model": "LLaMA-2-7B",
        "mode": mode,
        "device": gpu(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "input_sha256": hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
        "batch": 1,
        "prefill": M,
        "prompt": P,
        "steps": G,
        "seed": 0,
        "start": time.strftime("%F %T %Z"),
        "timing": "wall ms, GPU synchronized before and after request, identical teacher-forced IDs",
        "graph": {},
        "eager": {},
    }
    info(mode, "start", gpu())
    big = KV(M)

    def prefill():
        return forward(model, ids, big)

    for _ in range(3):
        raw = prefill()
    sync()
    for kind, fn in [("eager", prefill), ("graph", graph_call(prefill))]:
        fn()
        fn()
        vals = []
        for _ in range(7):
            dt, out = elapsed(fn)
            vals.append(dt)
        assert out.isfinite().all()
        diff = (out - raw).abs().max().item()
        r = {
            "prefill_ms": vals,
            "prefill_median_ms": median(vals),
            "prefill_tokens_s": M * 1000 / median(vals),
            "prefill_replay_max_abs_delta": diff,
            "prefill_gpu": gpu(),
        }
        metadata[kind].update(r)
        save(path, metadata)
        info(
            mode,
            kind,
            "prefill",
            round(r["prefill_tokens_s"], 2),
            "tok/s",
            r["prefill_gpu"],
        )
    del fn, prefill, out, raw
    big = None
    gc.collect()
    torch.cuda.empty_cache()
    c = KV(P + G)
    t = ids[:, P : P + 1].clone()
    idx = c.pos[P : P + 1].clone()

    def dec():
        return forward(model, t, c, idx)

    def reset():
        idx.fill_(P)
        t.copy_(ids[:, P : P + 1])
        return forward(model, ids[:, :P], c)

    reset()
    dec()
    dec()
    sync()
    replay = graph_call(dec)
    teacher = list(ids[:, P : P + G].split(1, 1))

    def run(fn, count, record=False):
        all_logits = []
        for token in teacher[:count]:
            t.copy_(token)
            out = fn()
            if record:
                all_logits.append(out.view(-1).clone())
            idx.add_(1)
        if record:
            return torch.stack(all_logits)
        return out

    reset()
    lg = run(replay, G, True)
    assert torch.isfinite(lg).all()
    reset()
    eg = run(dec, 3, True)
    delta = (eg - lg[:3]).abs().max().item()
    metadata["first3_graph_eager_logit_delta"] = delta
    metadata["nll_teacher_forced"] = F.cross_entropy(lg, ids[0, P + 1 : P + 1 + G]).item()
    torch.save(lg.cpu(), mode + "_logits.pt")
    for kind, fn in [("graph", replay), ("eager", dec)]:
        reset()
        run(fn, 6)
        sync()
        vals = []
        statuses = []
        for rep in range(nd if kind == "eager" else 5):
            reset()
            dt, last = elapsed(lambda fn=fn: run(fn, G))
            assert torch.isfinite(last).all()
            vals.append(dt / G)
            statuses.append(gpu())
            r = {
                "decode_ms_per_token": vals,
                "decode_median_ms": median(vals),
                "decode_tokens_s": 1000 / median(vals),
                "decode_gpu": statuses,
            }
            metadata[kind].update(r)
            save(path, metadata)
            info(
                mode,
                kind,
                "decode",
                rep + 1,
                round(1000 / vals[-1], 3),
                "tok/s",
                statuses[-1],
            )
    metadata["end"] = time.strftime("%F %T %Z")
    save(path, metadata)
    info("COMPLETE", mode)


@torch.no_grad()
def main(mode):
    info("Loading", mode, gpu())
    model, tokens = load()
    info("Loaded", mode, gpu())
    if mode != "bf16":
        from w4a4 import linear as qlinear

        qlinear.install(model, mode)
        info("Quantized", mode, gpu())
    test(model, tokens, mode)


if __name__ == "__main__":
    main(sys.argv[1])
