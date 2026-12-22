# LLaMA-2-7B downstream evaluation

We evaluated BF16 and W4A4 on the same questions so that changes in accuracy can be traced to individual predictions. The homepage reports six zero-shot tasks, including BoolQ. The original run documented here used MMLU as its sixth multiple-choice task and evaluated GSM8K separately. The first five tasks are common to both comparisons. [Homepage results](../README.md#zero-shot-task-accuracy) · [BoolQ evaluation](../results/boolq/README.md)

## Paired results from the original run

The original run covered 32,056 questions on RTX 3090 GPUs. The unweighted six-task mean was 60.74% for BF16 and 57.23% for W4A4, a drop of 3.51 percentage points. Four-shot GSM8K strict match fell from 15.62% to 7.73%. Changes below are computed from unrounded counts. [Main scores](../results/downstream/scores.csv) · [Auxiliary metrics](../results/downstream/auxiliary.csv)

![Paired accuracy and percentage-point changes for BF16 and W4A4](downstream.svg)

| Task | Examples | BF16 | W4A4 | Change (pp) | Only BF16 correct | Only W4A4 correct |
|---|---:|---:|---:|---:|---:|---:|
| PIQA | 1,838 | 77.97% | 77.09% | -0.87 | 61 | 45 |
| ARC-Easy | 2,376 | 76.30% | 74.12% | -2.19 | 125 | 73 |
| ARC-Challenge | 1,172 | 43.26% | 39.68% | -3.58 | 74 | 32 |
| WinoGrande | 1,267 | 68.98% | 66.46% | -2.53 | 135 | 103 |
| HellaSwag | 10,042 | 57.20% | 53.81% | -3.39 | 438 | 98 |
| MMLU | 14,042 | 40.72% | 32.21% | -8.51 | 2,519 | 1,324 |
| GSM8K | 1,319 | 15.62% | 7.73% | -7.88 | 143 | 39 |

PIQA showed the smallest accuracy drop (0.87 points). On WinoGrande, 135 previously correct answers became incorrect and 103 previously incorrect answers became correct, a net loss of 32. Across the 57 MMLU subjects, W4A4 scored higher in four, tied in one, and scored lower in 52. Subject sizes vary. [MMLU subject scores](../results/downstream/mmlu.csv)

## Scoring rules

Multiple-choice prompts used zero demonstrations and lm-evaluation-harness 0.4.2. The main metric selects the candidate with the largest total log likelihood. For four tasks, we also report accuracy after dividing log likelihood by candidate length in characters. MMLU uses its test split across 57 subjects, with equal weight per question. PIQA, HellaSwag, and WinoGrande use validation splits. ARC and GSM8K use test splits.

| Task | Scoring rule | BF16 | W4A4 | Change (pp) |
|---|---|---:|---:|---:|
| PIQA | Length-normalized | 78.94% | 77.53% | -1.41 |
| ARC-Easy | Length-normalized | 74.62% | 70.58% | -4.04 |
| ARC-Challenge | Length-normalized | 45.99% | 42.75% | -3.24 |
| HellaSwag | Length-normalized | 75.93% | 72.52% | -3.42 |
| GSM8K | Relaxed match | 15.62% | 7.81% | -7.81 |
| GSM8K | Marked answer extracted | 96.51% | 93.48% | -3.03 |

For GSM8K we used the first four training examples as demonstrations, stripped calculator annotations, sorted by prompt length, and greedily generated up to 256 tokens per example. Scoring stops at EOS or the start of the next question. Strict match compares the number after the first `####` marker against the answer, allowing currency symbols and thousands separators. The relaxed rule uses the last number if the marker is missing.

BF16 omitted an extractable marked answer on 46 questions and W4A4 on 86. Under relaxed scoring BF16 still answered 206 questions correctly, while W4A4 went from 102 to 103. The remaining difference was 7.81 percentage points.

## Model and evaluation checks

Both runs used the same base checkpoint, tokenizer, and SDPA attention implementation. Each process ran on one 24 GB RTX 3090. W4A4 replaced 224 linear projections, with groups of 128 and clipping factors of 1.0 for weights and 0.9 for activations. Embeddings, the output head, and the generation KV cache used BF16. [Model checksums](../results/downstream/model.sha256)

Multiple-choice tasks used batches of 16 candidate requests, except MMLU, which used eight. GSM8K used batches of 16, a static KV cache, and CUDA Graph replay. Repeated examples used to pad the last batch were excluded. The last 295 W4A4 math questions ran on a second RTX 3090 with the original batch boundaries and cache length. Each result pair was matched by task, subject, example ID, and input fingerprint.

Batched evaluation used grouped integer GEMM with the first existing kernel configuration to limit autotuning across input lengths. Single-request decode throughput is measured separately with fused GEMV. [Grouped GEMM](../w4a4/kernels/int8gemm.py) · [Fused GEMV](../w4a4/kernels/gemv.py)

For the first two GSM8K questions, we spot-checked the first two generation positions. The preferred token agreed between unpadded and batched cached evaluation for both models. The minimum W4A4 logit cosine similarity in that check was about 0.9914. With fixed batch shapes, independently concatenating keys and values and rebuilding the mask reproduced the first cached W4A4 decode step exactly.

## Recompute or rerun

From the repository root, recompute the tables from the saved example IDs, input fingerprints, and correctness flags using the Python standard library. The `bf16_only` and `w4a4_only` columns count questions answered correctly by just one model. [Paired examples](../results/downstream/pairs.csv.gz)

```bash
python3 -m benchmarks.downstream_report
python3 -m unittest discover -s tests -v
```

To repeat the original run, install CUDA PyTorch, supply the local model, and prepare the evaluation data. The harness may need network access to cache scoring components on first use. [GPU setup](../README.md#reproducing-the-results) · [Dataset manifest](../benchmarks/task_files.json)

```bash
python -m pip install -r requirements-eval.txt
python -m benchmarks.prepare_tasks
python -m benchmarks.prepare_tasks --check
export MODEL=/path/to/llama-2-7b
export CUDA_VISIBLE_DEVICES=0
OUT=runs/downstream-01
for mode in bf16 w4a4
do
  python -m benchmarks.tasks "$mode" piqa arc_easy arc_challenge winogrande hellaswag --batch 16 --out "$OUT"
  python -m benchmarks.tasks "$mode" mmlu --batch 8 --out "$OUT"
  python -m benchmarks.gsm "$mode" --batch 16 --out "$OUT"
done
python -m benchmarks.downstream_report --from-runs "$OUT" --out "$OUT-summary"
```

Completed choice tasks and saved GSM8K batches can resume. Use a fresh output directory when changing weights, quantization settings, batch size, or inputs. Hardware and software differences can affect greedy generation through floating-point rounding. [Choice evaluation](../benchmarks/tasks.py) · [Math generation](../benchmarks/gsm.py) · [Numeric scoring](../benchmarks/numeric_answer.py) · [Paired scoring](../benchmarks/downstream_report.py)
