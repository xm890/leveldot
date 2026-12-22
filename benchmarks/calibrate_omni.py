"""Block reconstruction for rotated E2M1 W4A4. See docs/omni.md."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.functional import mse_loss
from transformers import AutoModelForCausalLM

from w4a4.kernels.int8gemm import _gemm_i8_grouped
from w4a4.omni import BLOCK, MODE, SEED, G, deploy, parameters, prepare

SHARDS = 6
STEPS = 6
LET_LR = 0.005
LWC_LR = 0.01


def reduce_sum(x):
    if dist.is_initialized():
        dist.all_reduce(x)
    return x


def forward(layer, x, pos):
    return layer(x, position_ids=pos, use_cache=False)[0]


@torch.no_grad()
def propagate(layer, x, pos, ref=None, inplace=True):
    loss = torch.zeros((), device="cuda")
    for i in range(0, len(x), 4):
        z = x[i : i + 4]
        y = forward(layer, z, pos)
        if ref is not None:
            loss += mse_loss(y.float(), ref[i : i + 4].float()) * (len(z) / 128)
        if inplace:
            z.copy_(y)
    if ref is not None:
        return reduce_sum(loss).item()


def sizes(r):
    return len(range(r, 128, SHARDS))


def batches(shards, lid, epoch):
    # Keep the effective minibatches fixed even when running on fewer GPUs.
    chunks = []
    offset = 0
    for s in shards:
        g = torch.Generator().manual_seed(SEED + 100000 * lid + 100 * epoch + s)
        chunks.append((torch.randperm(sizes(s), generator=g) + offset).tensor_split(STEPS))
        offset += sizes(s)
    for j in range(STEPS):
        count = sum(sizes(s) // STEPS + int(j < sizes(s) % STEPS) for s in range(SHARDS))
        yield [c[j].cuda() for c in chunks], count


@torch.no_grad()
def sync(params):
    if dist.is_initialized():
        buf = reduce_sum(torch.cat([p.grad.flatten() for p in params]))
        for p, b in zip(params, buf.split([p.numel() for p in params])):
            p.grad.copy_(b.view_as(p))


def fit(layer, lid, x, target, pos, shards, epochs):
    let, lwc = prepare(layer, lid)
    params = let + lwc
    with torch.no_grad():
        for p in lwc:
            p.fill_(30.0)
        before = propagate(layer, x, pos, target, False)
        for p in lwc:
            p.fill_(3.0)
    opt = torch.optim.AdamW(
        [dict(params=let, lr=LET_LR), dict(params=lwc, lr=LWC_LR)],
        weight_decay=0.0,
        fused=True,
    )
    history = []
    for epoch in range(epochs):
        total = torch.zeros((), device="cuda")
        for micro, n in batches(shards, lid, epoch):
            opt.zero_grad(set_to_none=True)
            for idx in micro:
                pred = forward(layer, x.index_select(0, idx), pos)
                loss = mse_loss(pred.float(), target.index_select(0, idx).float())
                (loss * (len(idx) / n)).backward()
                total += loss.detach() * (len(idx) / 128)
            sync(params)
            opt.step()
            with torch.no_grad():
                for p in let:
                    p.clamp_(-1.5, 1.5)
                for p in lwc:
                    p.clamp_(-4.0, 8.0)
        value = reduce_sum(total).item()
        if not 0 <= value < float("inf"):
            raise ArithmeticError((lid, epoch, value))
        history.append(value)
        if lid == 0 and shards[0] == 0:
            print(f"epoch {epoch + 1} {value:.6g}", flush=True)
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        d = torch.cat(let).exp()
        a = torch.cat([p.flatten() for p in lwc]).sigmoid()
        return dict(
            layer=lid,
            initial_fake_mse=before,
            epoch_mse=history,
            scale_min=d.min().item(),
            scale_max=d.max().item(),
            clip_mean=a.mean().item(),
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=os.getenv("MODEL"))
    ap.add_argument("--input", default=os.getenv("CALIB"))
    ap.add_argument("--output", type=Path, default=os.getenv("OMNI_DIR"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    assert 1 <= world <= SHARDS and args.epochs > 0
    torch.cuda.set_device(local)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    _gemm_i8_grouped.configs = _gemm_i8_grouped.configs[:1]
    if world > 1:
        dist.init_process_group("nccl")
    start = time.time()
    shards = list(range(rank, SHARDS, world))
    tokens = torch.load(args.input, map_location="cpu", weights_only=True)
    assert tokens.shape == (128, 2048) and tokens.dtype == torch.long
    digest = hashlib.sha256(tokens.contiguous().numpy().tobytes()).hexdigest()
    tokens = torch.cat([tokens[r::SHARDS] for r in shards]).cuda()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    config = dict(
        mode=MODE,
        seed=SEED,
        block=BLOCK,
        group=G,
        input_sha256=digest,
        model="Llama-2-7b-hf",
        samples=128,
        seqlen=2048,
        epochs=args.epochs,
        steps_per_epoch=STEPS,
        let_lr=LET_LR,
        lwc_lr=LWC_LR,
        activation_clip=0.9,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(local),
        world=world,
    )
    configfile = out / "settings.json"
    if list(out.glob("layer-*")) and (
        not args.resume or json.loads(configfile.read_text()) != config
    ):
        raise ValueError("Use a fresh directory or --resume with the same settings")
    if rank == 0:
        configfile.write_text(json.dumps(config, indent=2))
        print(config, flush=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
    )
    assert len(model.model.layers) == 32 and model.config.hidden_size == 4096
    pos = torch.arange(2048, device="cuda")[None]
    with torch.no_grad():
        target = model.model.embed_tokens.cuda()(tokens)
        model.model.embed_tokens.cpu()
        x = target.clone()
    stats = []
    for lid in range(32):
        layer = model.model.layers[lid].cuda()
        propagate(layer, target, pos)
        path = out / f"layer-{lid:02d}.safetensors"
        info = path.with_suffix(".json")
        if args.resume and info.is_file() and path.is_file():
            prepare(layer, lid, load_file(str(path), device=f"cuda:{local}"))
            rec = json.loads(info.read_text())
        else:
            rec = fit(layer, lid, x, target, pos, shards, args.epochs)
            if rank == 0:
                save_file(parameters(layer), str(path))
        deploy(layer)
        rec["deployed_mse"] = propagate(layer, x, pos, target)
        assert 0 <= rec["deployed_mse"] < float("inf")
        stats.append(rec)
        if rank == 0:
            info.write_text(json.dumps(rec, indent=2))
            print(
                f"block {lid + 1}/32 {time.time() - start:.1f}s initial={rec['initial_fake_mse']:.5g} final={rec['deployed_mse']:.5g} clip={rec['clip_mean']:.4f} peak={torch.cuda.max_memory_allocated() / 1e9:.1f}GB",
                flush=True,
            )
        model.model.layers[lid] = nn.Identity()
        del layer
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    if rank == 0:
        (out / "calibration.json").write_text(
            json.dumps(dict(**config, layers=stats), indent=2, allow_nan=False) + "\n"
        )
        print("DONE calibration", flush=True)


if __name__ == "__main__":
    main()
