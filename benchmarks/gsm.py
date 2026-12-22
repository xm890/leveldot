"""Four-shot GSM8K. Fixed, matched prompts and greedy decoding on a static batched KV cache."""

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import torch

from .numeric_answer import number, predict
from .tasks import load_pair, save

MAX_NEW = 256


class Cache:
    def __init__(self, n, batch):
        self.n = n
        self.mem = torch.zeros(
            (32, 2, batch, 32, n, 128), device="cuda", dtype=torch.bfloat16
        )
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


@torch.no_grad()
def run_batch(model, batch, cap):
    kv = Cache(cap, batch)
    token = torch.empty((batch, 1), device="cuda", dtype=torch.long)
    idx = torch.zeros((1,), device="cuda", dtype=torch.long)
    start = torch.zeros_like(idx)
    lengths = torch.zeros((batch, 1), device="cuda", dtype=torch.long)
    ar = torch.arange(batch, device="cuda")

    def layers(x, pos, mask, cache_pos, cache=kv):
        for layer in model.model.layers:
            x = layer(
                x,
                attention_mask=mask,
                position_ids=pos,
                past_key_value=cache,
                use_cache=True,
                cache_position=cache_pos,
            )[0]
        return x

    def prefill(ids, lens):
        width = ids.size(1)
        idx.fill_(width)
        start.fill_(width)
        lengths.copy_(lens[:, None])
        ps = kv.pos[:width]
        kv.mem.zero_()
        y = layers(model.model.embed_tokens(ids), ps[None], None, ps)
        logits = model.lm_head(model.model.norm(y[ar, lens - 1])).float()
        token.copy_(logits.argmax(-1, keepdim=True))
        return logits

    def step():
        # Exclude right padding, preserving the physical batch stride in the KV cache.
        visible = (kv.pos[None] < lengths) | ((kv.pos[None] >= start) & (kv.pos[None] <= idx))
        mask = torch.zeros((batch, kv.n), device="cuda", dtype=torch.bfloat16).masked_fill_(
            ~visible, float("-inf")
        )
        y = layers(
            model.model.embed_tokens(token),
            lengths + (idx - start),
            mask[:, None, None, :],
            idx,
        )
        logits = model.lm_head(model.model.norm(y[:, 0])).float()
        token.copy_(logits.argmax(-1, keepdim=True))
        idx.add_(1)
        return logits

    graph = None

    def generate(ids, lens):
        nonlocal graph
        if graph is None:
            l0 = prefill(ids, lens)
            first = token.clone()
            l1 = step()
            second = token.clone()
            # Independently score unpadded prompts and the next step without the static cache.
            for i in range(2):
                seq = ids[i : i + 1, : int(lens[i])]
                for j, ref in enumerate((l0, l1)):
                    if j:
                        seq = torch.cat((seq, first[i : i + 1]), dim=1)
                    plain = model(seq, use_cache=False).logits[0, -1].float()
                    score = torch.nn.functional.cosine_similarity(plain, ref[i], dim=0).item()
                    print(
                        "check",
                        i,
                        j,
                        "cos",
                        score,
                        "same top1",
                        plain.argmax().item() == ref[i].argmax().item(),
                    )
                    # The unpadded full prefix uses another SDPA reduction shape.
                    # Retain this comparison as a diagnostic, then check equal-shape
                    # logits strictly against an independent K/V assembly below.
                    assert torch.isfinite(plain).all() and torch.isfinite(ref[i]).all()

            class Reference:
                def update(self, k, v, i, kw):
                    w = ids.size(1)

                    def combine(buf, new):
                        return torch.cat(
                            [buf[:, :, :w], new, torch.zeros_like(buf[:, :, w + 1 :])],
                            dim=2,
                        )

                    return combine(kv.mem[i, 0], k), combine(kv.mem[i, 1], v)

            mask = torch.full(
                (batch, 1, 1, kv.n), float("-inf"), dtype=torch.bfloat16, device="cuda"
            )
            for j, n in enumerate(lens.tolist()):
                mask[j, :, :, :n] = 0
            mask[:, :, :, ids.size(1)] = 0
            first_pos = torch.tensor([ids.size(1)], device="cuda")
            ref_h = layers(
                model.model.embed_tokens(first),
                lens[:, None],
                mask,
                first_pos,
                Reference(),
            )
            assembled = model.lm_head(model.model.norm(ref_h[:, 0])).float()
            torch.testing.assert_close(assembled, l1, atol=0, rtol=0)
            print("independent KV + mask exact", flush=True)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    step()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                next_logits = step()
            prefill(ids, lens)
            assert torch.equal(token, first)
            graph.replay()
            assert torch.equal(token, second) and torch.isfinite(next_logits).all()
            print("smoke passed", flush=True)
        result = torch.empty((batch, MAX_NEW), device="cuda", dtype=torch.long)
        prefill(ids, lens)
        result[:, 0].copy_(token[:, 0])
        for i in range(1, MAX_NEW):
            graph.replay()
            result[:, i].copy_(token[:, 0])
        return result.tolist()

    return generate


def gsm_prompts(folder):
    example_path = folder / "train_fewshot.jsonl"
    if not example_path.is_file():
        example_path = folder / "train.jsonl"
    train = [json.loads(x) for x in example_path.read_text().splitlines()[:4]]
    test = [json.loads(x) for x in (folder / "test.jsonl").read_text().splitlines()]
    assert len(test) == 1319
    examples = "\n\n".join(
        "Question: " + r["question"] + "\nAnswer: " + re.sub(r"<<.*?>>", "", r["answer"])
        for r in train[:4]
    )
    prompts = [examples + "\n\nQuestion: " + r["question"] + "\nAnswer:" for r in test]
    return test, prompts


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode",
        choices=["bf16", "w4a4", "w4a16", "w16a4", "w4a4h", "w16a4h", "w4a4hg", "w4a4ho"],
    )
    p.add_argument("--model", default=os.getenv("MODEL"))
    p.add_argument("--omni-dir", type=Path, default=os.getenv("OMNI_DIR"))
    p.add_argument("--gptq-dir", type=Path, default=os.getenv("GPTQ_DIR"))
    p.add_argument("--gsm", type=Path, default=os.getenv("GSM_DIR", "data/downstream"))
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    if not a.model:
        p.error("Supply --model or set MODEL to the local LLaMA-2-7B directory.")
    a.out.mkdir(exist_ok=True, parents=True)
    assert a.batch >= 2 and 0 <= a.shard < a.shards
    test, prompts = gsm_prompts(a.gsm)
    digests = [hashlib.sha256(s.encode()).hexdigest() for s in prompts]
    model, tok = load_pair(a.mode, a.model, a.gptq_dir, a.omni_dir)
    tokens = tok(prompts, add_special_tokens=True)["input_ids"]
    cap = max(map(len, tokens)) + MAX_NEW
    print("cache length", cap, "n", len(test), "batch", a.batch, flush=True)
    assert cap <= 4096
    generate = run_batch(model, a.batch, cap)
    result = a.out / f"{a.mode}-gsm8k-{a.shard}-{a.shards}.json"
    rows = []
    if result.exists():
        existing = json.loads(result.read_text())
        if (
            existing["batch"] != a.batch
            or existing["mode"] != a.mode
            or existing["shots"] != 4
        ):
            raise ValueError(
                "Existing results have incompatible settings. Choose a new output path."
            )
        rows = existing["items"]
    order_all = sorted(range(len(test)), key=lambda i: len(tokens[i]))
    # Distribute whole batches so sequence padding matches the unsharded run.
    ordered = [i for j, i in enumerate(order_all) if (j // a.batch) % a.shards == a.shard]
    assert all(r[0] == ordered[j] and r[1] == digests[r[0]] for j, r in enumerate(rows))
    t = time.time()
    for offset in range(len(rows), len(ordered), a.batch):
        order = ordered[offset : offset + a.batch]
        batch = order + [order[-1]] * (a.batch - len(order))
        lens = [len(tokens[i]) for i in batch]
        ids = torch.tensor(
            [tokens[i] + [0] * (max(lens) - len(tokens[i])) for i in batch],
            device="cuda",
        )
        sequences = generate(ids, torch.tensor(lens, device="cuda"))
        for seq, i in zip(sequences, order):
            if tok.eos_token_id in seq:
                seq = seq[: seq.index(tok.eos_token_id)]
            text = tok.decode(seq, skip_special_tokens=True)
            strict, loose = predict(text)
            target = number(test[i]["answer"].split("####")[-1])
            assert target is not None
            rows.append(
                [
                    i,
                    digests[i],
                    int(number(strict) == target),
                    int(number(loose) == target),
                    int(strict is not None),
                ]
            )
        save(
            result,
            {
                "task": "gsm8k",
                "mode": a.mode,
                "batch": a.batch,
                "shots": 4,
                "count": len(rows),
                "num_shards": a.shards,
                "shard": a.shard,
                "items": rows,
            },
        )
        print(
            "progress",
            a.mode,
            len(rows),
            len(ordered),
            "score",
            sum(r[2] for r in rows),
            "time",
            round(time.time() - t, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
