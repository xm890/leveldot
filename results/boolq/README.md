# BoolQ zero-shot accuracy

| Method | Correct / validation examples | Accuracy |
|---|---:|---:|
| BF16 | 2,538 / 3,270 | 77.61% |
| Ours (W4A4) | 2,474 / 3,270 | 75.66% |

Both runs used the same LLaMA-2-7B checkpoint on an RTX 3090. W4A4 replaced the 224 attention and feed-forward projections across 32 layers with our grouped integer kernels. We used the English BoolQ task in lm-evaluation-harness 0.4.2, template version 2.0, batch size 16, and unnormalized accuracy (`acc`).

We evaluated the entire validation split. The harness loads the training split during setup and supplies zero demonstrations. Each prompt contains a passage, a question, and the prefix `Answer:`. The model selects the continuation with the higher log likelihood from `no` and `yes`. [SuperGLUE BoolQ dataset](https://huggingface.co/datasets/aps/super_glue/tree/main/boolq)

Each result file contains the example ID, a fingerprint of the prompt and options, and a correctness flag. The two runs use identical inputs and ordering. [BF16 predictions and scores](bf16-boolq.json) · [W4A4 predictions and scores](w4a4-boolq.json) · [Dataset checksums](../../benchmarks/task_files.json) · [Model checksums](../downstream/model.sha256)

## Reproduce the evaluation

Run these commands from the repository root after installing CUDA PyTorch and the evaluation dependencies.

```bash
export MODEL=/path/to/llama-2-7b
python -m benchmarks.prepare_tasks --tasks boolq
python -m benchmarks.tasks w4a4 boolq --batch 16 --out runs/boolq
python -m benchmarks.tasks bf16 boolq --batch 16 --out runs/boolq
```
