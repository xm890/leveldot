"""Run matched multiple-choice evaluations on the packaged E2M1 linear layers."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_pair(mode, model_path, gptq_dir=None, omni_dir=None):
    torch.set_num_threads(3)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    model.config.use_cache = False
    if mode == "w4a4":
        from w4a4.kernels.int8gemm import _gemm_i8_grouped
        from w4a4.linear import W4, install

        # Avoid re-tuning for every distinct sequence length. Keep the same tensor math.
        _gemm_i8_grouped.configs = _gemm_i8_grouped.configs[:1]
        install(model, "opt")
        assert sum(isinstance(m, W4) for m in model.modules()) == 224
    elif mode in ("w4a16", "w16a4"):
        from w4a4.ablation import install_ablation

        install_ablation(model, mode)
    elif mode in ("w4a4h", "w16a4h"):
        from w4a4.hadamard import install_hadamard
        from w4a4.kernels.int8gemm import _gemm_i8_grouped

        if mode == "w4a4h":
            _gemm_i8_grouped.configs = _gemm_i8_grouped.configs[:1]
        install_hadamard(model, mode)
    elif mode == "w4a4hg":
        from w4a4.gptq import install_gptq
        from w4a4.kernels.int8gemm import _gemm_i8_grouped

        _gemm_i8_grouped.configs = _gemm_i8_grouped.configs[:1]
        install_gptq(model, gptq_dir)
    elif mode == "w4a4ho":
        from w4a4.kernels.int8gemm import _gemm_i8_grouped
        from w4a4.linear import W4
        from w4a4.omni import install_omni

        _gemm_i8_grouped.configs = _gemm_i8_grouped.configs[:1]
        install_omni(model, omni_dir)
        assert sum(isinstance(m, W4) for m in model.modules()) == 224
    elif mode != "bf16":
        raise ValueError(mode)
    model.eval()
    return model, tokenizer


def save(path, result):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def local_data(folder, extra):
    import datasets
    import pyarrow.parquet as pq

    files = json.loads(Path(__file__).with_name("task_files.json").read_text())
    cache = {}

    def load(path, name=None, *args, **kwargs):
        family = path.lower().split("/")[-1].replace("ai2_arc", "arc")
        if family == "super_glue" and name == "boolq":
            family = "boolq"
        key = (family, name)
        if key not in cache:
            d = {}
            if family == "hellaswag":
                for split in ("train", "validation"):
                    d[split] = datasets.Dataset(
                        pq.read_table(extra / f"hellaswag-{split}.parquet")
                    )
            elif family in ("mmlu", "mmlu_no_train"):
                for split in ["test", "dev"]:
                    d[split] = datasets.Dataset(
                        pq.read_table(
                            extra / f"mmlu-{split}.parquet",
                            filters=[("subject", "=", name)],
                        )
                    )
            else:
                for item in files:
                    if item["name"] != family or (family == "arc" and name != item["config"]):
                        continue
                    source = folder / item["file"]
                    assert hashlib.sha256(source.read_bytes()).hexdigest() == item["sha256"]
                    d[item["split"]] = datasets.Dataset(pq.read_table(source))
            if not d:
                raise ValueError((path, name))
            cache[key] = datasets.DatasetDict(d)
        split = kwargs.get("split")
        return cache[key][split] if split else cache[key]

    datasets.load_dataset = load


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode",
        choices=["bf16", "w4a4", "w4a16", "w16a4", "w4a4h", "w16a4h", "w4a4hg", "w4a4ho"],
    )
    p.add_argument("tasks", nargs="+")
    p.add_argument("--model", default=os.getenv("MODEL"))
    p.add_argument("--omni-dir", type=Path, default=os.getenv("OMNI_DIR"))
    p.add_argument("--gptq-dir", type=Path, default=os.getenv("GPTQ_DIR"))
    p.add_argument("--data", type=Path, default=os.getenv("TASK_DIR", "data/downstream"))
    p.add_argument(
        "--extra", type=Path, help="Optional separate directory for HellaSwag and MMLU"
    )
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--choice-worker",
        choices=["main", "helper"],
        help="Split HellaSwag by complete batches using a fresh shared output folder",
    )
    a = p.parse_args()
    if a.choice_worker and (a.tasks != ["hellaswag"] or a.limit or a.batch != 16):
        p.error("Split workers are for full HellaSwag at batch 16 only")
    if not a.model:
        p.error("Supply --model or set MODEL to the local LLaMA-2-7B directory.")
    a.extra = a.extra or a.data
    a.out.mkdir(exist_ok=True, parents=True)
    print("loading harness", flush=True)
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager

    local_data(a.data, a.extra)
    print("indexing tasks", flush=True)
    manager = TaskManager()
    model, tok = load_pair(a.mode, a.model, a.gptq_dir, a.omni_dir)
    lm = HFLM(
        pretrained=model,
        tokenizer=tok,
        batch_size=a.batch,
        max_length=4096,
        device="cuda:0",
    )
    if a.choice_worker:
        from .split_choices import split_hellaswag

        split_hellaswag(lm, a.choice_worker, a.out / a.mode)
    print("ready", a.mode, torch.cuda.get_device_name(), flush=True)
    tasks = []
    for task in a.tasks:
        if task == "mmlu":
            import pyarrow.parquet as pq

            subjects = sorted(
                set(
                    pq.read_table(a.extra / "mmlu-test.parquet", columns=["subject"])
                    .column(0)
                    .to_pylist()
                )
            )
            assert len(subjects) == 57
            tasks.extend("mmlu_" + x for x in subjects)
        else:
            tasks.append(task)
    smoke_done = False
    for task in tasks:
        if not a.limit and (a.out / f"{a.mode}-{task}.json").exists():
            continue
        limits = [3, None]
        if task.startswith("mmlu_"):
            if smoke_done:
                limits = [None]
            smoke_done = True
        for limit in [a.limit] if a.limit else limits:
            started = time.time()
            print("starting", task, limit, flush=True)
            raw = evaluator.simple_evaluate(
                model=lm,
                tasks=[task],
                num_fewshot=0,
                log_samples=True,
                batch_size=a.batch,
                limit=limit,
                bootstrap_iters=0,
                task_manager=manager,
            )
            for name, rows in raw["samples"].items():
                items = []
                for r in rows:
                    digest = hashlib.sha256(
                        json.dumps(r["arguments"], ensure_ascii=False, default=str).encode()
                    ).hexdigest()
                    row = [r["doc_id"], digest, int(r["acc"])]
                    if "acc_norm" in r:
                        row.append(int(r["acc_norm"]))
                    items.append(row)
                scores = {"acc": sum(x[2] for x in items) / len(items)}
                if len(items[0]) == 4:
                    scores["acc_norm"] = sum(x[3] for x in items) / len(items)
                for k, v in scores.items():
                    assert abs(raw["results"][name][k + ",none"] - v) < 1e-8
                print(
                    "RESULT",
                    a.mode,
                    name,
                    limit,
                    len(items),
                    scores,
                    round(time.time() - started, 1),
                    flush=True,
                )
                result = {
                    "mode": a.mode,
                    "task": name,
                    "count": len(items),
                    "batch": a.batch,
                    "shots": 0,
                    "elapsed": time.time() - started,
                    "scores": scores,
                    "items": items,
                }
                save(a.out / f"{a.mode}-{name}{'-smoke' if limit else ''}.json", result)


if __name__ == "__main__":
    main()
