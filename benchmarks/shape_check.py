"""Probe how right padding and shape changes affect first-step GSM8K logits."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity

from .gsm import MAX_NEW, Cache, gsm_prompts
from .tasks import load_pair


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["w16a4", "w4a16", "w4a4h", "w16a4h", "w4a4hg", "w4a4ho"])
    p.add_argument("--model", default=os.getenv("MODEL"))
    p.add_argument("--omni-dir", type=Path, default=os.getenv("OMNI_DIR"))
    p.add_argument("--gptq-dir", type=Path, default=os.getenv("GPTQ_DIR"))
    p.add_argument("--gsm", type=Path, default=os.getenv("GSM_DIR", "data/downstream"))
    p.add_argument("--out", type=Path, default=Path("out/checks"))
    a = p.parse_args()
    _, prompts = gsm_prompts(a.gsm)
    model, tok = load_pair(a.mode, a.model, a.gptq_dir, a.omni_dir)
    tokens = tok(prompts, add_special_tokens=True)["input_ids"]
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))[:16]
    lens = torch.tensor([len(tokens[i]) for i in order], device="cuda")
    width = int(lens.max())
    rows = torch.arange(len(order), device="cuda")
    ids = torch.tensor(
        [tokens[i] + [0] * (width - len(tokens[i])) for i in order], device="cuda"
    )

    def plain(batch, lens):
        z = model.model(batch, use_cache=False).last_hidden_state
        return model.lm_head(z[torch.arange(batch.size(0), device="cuda"), lens - 1]).float()

    def cached():
        kv = Cache(max(map(len, tokens)) + MAX_NEW, len(order))
        pos = kv.pos[:width]
        z = model.model.embed_tokens(ids)
        for layer in model.model.layers:
            z = layer(
                z,
                attention_mask=None,
                position_ids=pos[None],
                past_key_value=kv,
                use_cache=True,
                cache_position=pos,
            )[0]
        return model.lm_head(model.model.norm(z[rows, lens - 1])).float()

    first = cached()
    torch.cuda.empty_cache()
    same = plain(ids, lens)
    diff_pad = ids.masked_fill(torch.arange(width, device="cuda")[None] >= lens[:, None], 1)
    pad = plain(diff_pad, lens)
    packed = torch.cat([plain(ids[j : j + 1], lens[j : j + 1]) for j in range(len(order))])
    unpadded = torch.cat(
        [plain(ids[j : j + 1, :n], lens[j : j + 1]) for j, n in enumerate(lens.tolist())]
    )
    result = {
        "mode": a.mode,
        "batch": len(order),
        "width": width,
        "prompt_sha256": [hashlib.sha256(prompts[i].encode()).hexdigest() for i in order],
    }
    for kind, z in (
        ("no_cache", same),
        ("changed_pad_token", pad),
        ("batch_one_padded", packed),
        ("batch_one_unpadded", unpadded),
    ):
        assert torch.isfinite(z).all()
        entry = {
            "logits_equal": torch.equal(first, z),
            "top1_equal": int((first.argmax(-1) == z.argmax(-1)).sum()),
            "min_cos": float(cosine_similarity(first, z).min()),
        }
        print(kind, entry, flush=True)
        result[kind] = entry
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.mode}.json").write_text(json.dumps(result, indent=2) + "\n")
    torch.testing.assert_close(first, same, atol=0, rtol=0)
    torch.testing.assert_close(first, pad, atol=0, rtol=0)


if __name__ == "__main__":
    main()
