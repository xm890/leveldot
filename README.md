# LevelDot — Nonuniform Quantization for Integer Inference in Large Language Models

We found a bottleneck when running LLaMA-2-7B with 4-bit weights and activations on a single **RTX 3090 (24 GB)**. When we unpacked W4A4 values into BF16 tensors before each multiplication, decode throughput fell from **46.79 tokens/s** for the BF16 baseline to **22.79 tokens/s**. The nonuniform codes reduced the size of the packed weights, but the kernel still had to write and reread the expanded operands.

We represent each quantized value as a signed integer code times a group scale. This lets us keep the fine spacing of the codebook near zero and use the codes directly in matrix products. During prefill, we apply the scales after each group dot product. During decode, we fuse weight unpacking with the matrix-vector product. With single-request CUDA Graph replay, these kernels reached **5,698.24 tokens/s for prefill (1.30× BF16)** and **67.87 tokens/s for decode (1.45× BF16)**. Across six zero-shot tasks, mean accuracy was **64.47%** for W4A4 and **66.89%** for BF16.

## Quantization and inference

![W4A4 framework showing the weight and activation encoders, their shared nonuniform codebook, and the grouped GEMM and fused GEMV paths to a BF16 output.](assets/quantization-integer-dot.svg)

**Figure 1. Groupwise W4A4 quantization and inference for a linear layer.** (a) Weights are encoded at load time and activations on each forward pass. Both use the same nonuniform levels, with a separate scale for each group of 128 input channels. (b) Multiple input rows use grouped integer GEMM. A single input row uses fused GEMV, which reads packed weights directly. Both paths apply the weight and activation scales and return a BF16 projection. [Vector PDF](assets/quantization-integer-dot.pdf)

**Preserve small values across groups with different ranges.** With only four bits, a uniform step large enough to cover a group's largest values can round nearby small values to the same code. We split each weight or activation row into groups of 128 input channels. Within each group we use closely spaced levels near zero and progressively wider gaps at larger magnitudes. We encode weights once at load time using each group's maximum magnitude. For activations, we recompute the scale on each forward pass and clip at 90% of the group maximum. The two operands share the codebook and have independent FP32 scales. [Groupwise encoder](w4a4/kernels/int8gemm.py)

**Reuse weights across prompt tokens.** Prefill supplies several activation rows for the same weight matrix. Because all terms in a group dot product share the same pair of scales, the kernel multiplies INT8 codes on Tensor Cores, accumulates in INT32, and scales the partial sum once. It sums across groups in FP32 and writes BF16 output. In the matched kernel ablation, enabling grouped GEMM reduced time to the first token from **525.7 ms to 361.6 ms**. [Grouped GEMM implementation](w4a4/kernels/int8gemm.py) · [Kernel ablation measurements](results/rtx3090/REPORT.md)

**Unpack weights where decode consumes them.** Single-request decode uses one activation row per token. Materializing a decoded weight matrix adds a full intermediate write and read. Our fused GEMV kernel reads two weights per byte, decodes them in registers, multiplies them by their activation codes, and scales and reduces the products in the same launch. Across the first layer's seven projections, fusion reduced kernel time from **0.6805 ms to 0.3162 ms** with identical output values. [Fused GEMV implementation](w4a4/kernels/gemv.py) · [Projection measurements](results/rtx3090/ops.json)

The runtime keeps two weight layouts. Prefill uses expanded INT8 codes, while decode reads packed 4-bit codes. Including one FP32 scale per 128 weights, the packed decode layout averages **4.25 bits per weight**. Total GPU memory also includes the prefill layout and other model tensors.

## Hardware and software

| Component | Benchmark configuration |
|---|---|
| GPU | One NVIDIA GeForce RTX 3090, 24 GB |
| Model | [LLaMA-2-7B](#ref-llama), 32 layers, 7 quantized linear projections per layer (224 total) |
| Precision | W4A4 for attention and feed-forward projections. Embeddings, the output head, and the KV cache use BF16. |
| Software | Linux, Python 3.10, PyTorch 2.2.1+cu121, Triton 2.2.0, Transformers 4.40.1 |

## Results

### Zero-shot task accuracy

All three methods use LLaMA-2-7B with W4A4 quantization. Scores are percentages, and the mean weights each task equally. This project reports unnormalized accuracy (`acc`). The OmniQuant and SmoothQuant scores come from Table D1 of the [DuQuant paper](#ref-duquant) and follow its evaluation protocol. The locally measured BF16 results provide a matched baseline for measuring accuracy loss. [Scores for the first five tasks](results/downstream/scores.csv) · [BoolQ results](results/boolq/README.md)

| Method | PIQA | ARC-Easy | ARC-Challenge | WinoGrande | HellaSwag | BoolQ | Six-task mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| OmniQuant | 65.61 | 44.28 | 30.38 | 51.85 | 53.51 | 62.66 | 51.38 |
| SmoothQuant | 60.17 | 35.23 | 27.13 | 49.57 | 37.08 | 57.92 | 44.52 |
| Ours | **77.09** | **74.12** | **39.68** | **66.46** | **53.81** | **75.66** | **64.47** |

### Language modeling perplexity

We measured the BF16 baseline and our W4A4 implementation using the same model checkpoint and the same 2,048-token windows (166 on WikiText-2 and 256 on C4). The SmoothQuant and OmniQuant results come from the [OmniQuant paper](#ref-omniquant). Bold values mark the lowest perplexity among W4A4 methods for each dataset. [Input manifests and per-window results](results/ppl/README.md)

| Method | Precision | WikiText-2 PPL ↓ | C4 PPL ↓ |
|---|---|---:|---:|
| Floating-point baseline | BF16 | 5.47 | 6.97 |
| [SmoothQuant](#ref-smoothquant) | W4A4 | 83.12 | 77.27 |
| [OmniQuant](#ref-omniquant) | W4A4 | 14.26 | 18.02 |
| Ours | W4A4 | **6.41** | **8.12** |

### Full-model inference performance

All three configurations run a single request on the same RTX 3090 using CUDA Graph replay. Both W4A4 configurations use identical quantization rules. **Ours (w/o kernel)** explicitly dequantizes weights and activations to BF16 before multiplication. **Ours** uses grouped integer GEMM for prefill and fused GEMV for decode.

| Method | Prefill (tokens/s ↑) | Decode (tokens/s ↑) | End-to-end latency (s ↓) |
|---|---:|---:|---:|
| BF16 | 4,374.42 | 46.79 | 3.549 |
| Ours (w/o kernel) | 3,971.95 | 22.79 | 6.529 |
| Ours | **5,698.24 (1.30×)** | **67.87 (1.45×)** | **2.669 (1.33×)** |

Parentheses show speedup over BF16. The prefill benchmark processes a 2,048-token prompt. The separate decode benchmark fills the cache with 512 tokens, then feeds 128 fixed tokens one at a time. The end-to-end benchmark starts with 2,048 input tokens and greedily generates 128 new tokens. Latency is the median of three runs. Decode throughput depends on execution mode. In eager mode, our implementation achieved 10.40 tokens/s and BF16 achieved 28.51 tokens/s. [Benchmark settings and kernel ablations](results/rtx3090/REPORT.md)

## Reproducing the results

### Inspect the saved measurements

Run these commands from the repository root to summarize the saved throughput, task accuracy, and ablation results using the Python standard library.

```bash
python3 -m benchmarks.report
python3 -m benchmarks.downstream_report
python3 -m benchmarks.ablation_report
```

### Run the GPU benchmarks

On Linux with CUDA, create the environment and run a smoke test on random tensors.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.run --suite smoke
```

For full-model benchmarks, provide a local LLaMA-2-7B checkpoint in Transformers format and a token tensor saved with `torch.save`. The tensor must have shape `[1, L]` with at least 2,048 tokens. Use a fresh output directory for each run.

```bash
export CUDA_VISIBLE_DEVICES=0
export MODEL=/path/to/llama-2-7b
export TOKENS=/path/to/wikitext2.pt
python -m benchmarks.run --suite check-model --model "$MODEL" --tokens "$TOKENS"
python -m benchmarks.run --suite all --model "$MODEL" --tokens "$TOKENS" --out runs/first
python -m benchmarks.report runs/first
```

Task accuracy and perplexity have separate evaluation scripts. The linked records include data preparation steps and reproduction commands. [Downstream evaluation script](benchmarks/tasks.py) · [BoolQ](results/boolq/README.md) · [Perplexity](results/ppl/README.md)

## References

1. <a id="ref-llama"></a>Hugo Touvron et al. [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288). 2023.
2. <a id="ref-duquant"></a>Haokun Lin et al. [DuQuant: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs](https://arxiv.org/html/2406.01721v3#A4). NeurIPS 2024.
3. <a id="ref-omniquant"></a>Wenqi Shao et al. [OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models](https://arxiv.org/html/2308.13137). ICLR 2024.
4. <a id="ref-smoothquant"></a>Guangxuan Xiao et al. [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438). ICML 2023.
