"""BOS-only sampling from Llama-2-7B with segment-local attention, T=1."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from .gsm import Cache
from .tasks import load_pair, save

LENGTH = 2048
BATCH = 8
COUNT = 16
SEED = 20261222


def digest(x):
    return hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.no_grad()
def generate(model, bos, eos, indices, folder):
    cache = Cache(LENGTH, BATCH)
    token = torch.full((BATCH, 1), bos, device="cuda", dtype=torch.long)
    idx = torch.zeros((1,), device="cuda", dtype=torch.long)
    first = torch.zeros_like(token)

    def reset():
        token.fill_(bos)
        idx.zero_()
        first.zero_()
        cache.mem.zero_()

    def step():
        # A fresh segment cannot attend to earlier documents, even on the same row.
        restart = token.eq(eos)
        first.copy_(torch.where(restart, idx + 1, first))
        visible = (cache.pos[None] >= torch.minimum(first, idx)) & (cache.pos[None] <= idx)
        mask = torch.zeros(visible.shape, device="cuda", dtype=torch.bfloat16).masked_fill_(
            ~visible, float("-inf")
        )
        pos = (idx - first).clamp(min=0)
        y = model.model.embed_tokens(token)
        for layer in model.model.layers:
            y = layer(
                y,
                attention_mask=mask[:, None, None, :],
                position_ids=pos,
                past_key_value=cache,
                use_cache=True,
                cache_position=idx,
            )[0]
        logits = model.lm_head(model.model.norm(y[:, 0])).float()
        token.copy_(
            torch.where(
                restart,
                bos,
                (logits - torch.empty_like(logits).exponential_().log()).argmax(
                    dim=-1, keepdim=True
                ),
            )
        )
        idx.add_(1)
        return logits

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = step()
    reset()
    graph.replay()
    ref = logits.clone()
    assert torch.isfinite(ref).all()
    token.fill_(eos)
    graph.replay()
    assert (token == bos).all()
    graph.replay()
    torch.testing.assert_close(ref, logits, rtol=0, atol=0)
    print("BOS restart checked", flush=True)
    for j in indices:
        reset()
        torch.cuda.manual_seed(SEED + j)
        results = torch.empty((BATCH, LENGTH), device="cuda", dtype=torch.long)
        results[:, 0] = bos
        failed = torch.zeros((), dtype=torch.bool, device="cuda")
        for i in range(1, LENGTH):
            graph.replay()
            results[:, i].copy_(token[:, 0])
            failed.logical_or_(~torch.isfinite(logits).all())
            if i % 512 == 0:
                torch.cuda.synchronize()
                print("batch", j, "length", i, flush=True)
        if failed.item():
            raise ValueError("Non-finite model logits")
        result = results.cpu()
        path = folder / f"batch-{j:02}.pt"
        if path.exists():
            raise FileExistsError(path)
        torch.save(result, path)
        print("saved", j, digest(result), int((result == eos).sum()), flush=True)


def merge(folder):
    rows = [
        torch.load(folder / f"batch-{i:02}.pt", map_location="cpu", weights_only=True)
        for i in range(COUNT)
    ]
    x = torch.cat(rows)
    assert x.shape == (BATCH * COUNT, LENGTH) and x.dtype == torch.long
    assert 0 <= int(x.min()) and int(x.max()) < 32000
    assert x[:, 0].eq(1).all() and x[:, 1:][x[:, :-1].eq(2)].eq(1).all()
    assert len(set(map(digest, x))) == len(x)
    settings = dict(
        model="Llama-2-7b-hf",
        dtype="bfloat16",
        bos=1,
        eos=2,
        temperature=1.0,
        top_k=None,
        top_p=1.0,
        seed_first=SEED,
        batch=BATCH,
        shape=list(x.shape),
        batches=[digest(t) for t in rows],
        input_sha256=digest(x),
        distinct_tokens=len(torch.unique(x)),
        eos_total=int(x.eq(2).sum()),
        segments=int(x[:, :-1].eq(2).sum()) + len(x),
        unique_rows=len(set(map(digest, x))),
        max_token_share=float(torch.bincount(x.flatten()).max()) / x.numel(),
    )
    if (folder / "self.pt").exists():
        raise FileExistsError(folder / "self.pt")
    torch.save(x, folder / "self.pt")
    save(folder / "generator.json", settings)
    print(json.dumps(settings))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=os.getenv("MODEL"))
    p.add_argument("--out", type=Path, default=Path("generated"))
    p.add_argument("--indices", type=int, nargs="+", default=list(range(COUNT)))
    p.add_argument("--merge", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.merge:
        merge(a.out)
        return
    if not a.model or not set(a.indices) <= set(range(COUNT)):
        p.error("Provide MODEL and batch indices in 0..15")
    model, tok = load_pair("bf16", a.model)
    assert (tok.bos_token_id, tok.eos_token_id) == (1, 2)
    generate(model, 1, 2, a.indices, a.out)


if __name__ == "__main__":
    main()
