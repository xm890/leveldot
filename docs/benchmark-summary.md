# W4A4 inference benchmarks

## Throughput and request latency

All runs used one RTX 3090. Prefill processes 2,048 input tokens. The decode benchmark starts with a 512-token prompt and feeds 128 fixed tokens one at a time. Both W4A4 paths use the same quantization rules. The baseline reconstructs BF16 operands, while the optimized path consumes integer codes. Throughput is in tokens/s.

| Execution mode | Stage | BF16 | Ours (w/o kernel) | Ours | Speedup over BF16 |
|---|---|---:|---:|---:|---:|
| CUDA Graph | Prefill | 4,374.42 | 3,971.95 | **5,698.24** | **1.30×** |
| CUDA Graph | Decode | 46.79 | 22.79 | **67.87** | **1.45×** |
| Eager | Prefill | 4,397.21 | 3,991.69 | **5,686.46** | 1.29× |
| Eager | Decode | **28.51** | 8.09 | 10.40 | 0.36× |

Graph replay changes the decode result materially. Our fused path reached 67.87 tokens/s with replay and 10.40 tokens/s in eager mode. The reported 1.45× speedup compares the two graph-replay runs.

The end-to-end test uses a 2,048-token prompt and greedily generates 128 new tokens. Each row is the median of three runs with CUDA Graph replay.

| Implementation | Time to first token | Request latency | Output tokens/s | Speedup over BF16 |
|---|---:|---:|---:|---:|
| BF16 | 456.1 ms | 3.549 s | 36.07 | 1.00× |
| Ours (w/o kernel) | 525.7 ms | 6.529 s | 19.61 | 0.54× |
| W4A4 + grouped integer GEMM | **361.6 ms** | 6.368 s | 20.10 | 0.56× |
| W4A4 + grouped integer GEMM + fused GEMV | 363.4 ms | **2.669 s** | **47.96** | **1.33×** |

Enabling grouped GEMM reduced time to first token from 525.7 to 361.6 ms. Adding fused GEMV reduced request latency from 6.368 to 2.669 s. In a separate test of the first layer's seven projections, holding integer GEMV arithmetic fixed and fusing the unpack step reduced time from 0.6805 to 0.3162 ms. Outputs matched element by element. [Projection measurements](../results/rtx3090/ops.json) · [Full timing report](../results/rtx3090/REPORT.md)

## Accuracy of the original evaluation suite

The original paired run covered 32,056 questions. Its six-task mean includes MMLU. The project homepage instead uses BoolQ in the six-task mean. GSM8K is scored separately with four examples in the prompt. [Original task scores](../results/downstream/scores.csv) · [BoolQ evaluation](../results/boolq/README.md)

| Metric | BF16 | W4A4 |
|---|---:|---:|
| Six-task mean (original suite) | 60.74% | 57.23% |
| GSM8K strict match | 15.62% | 7.73% |

Quantizing weights alone reduced the original six-task mean by 0.97 percentage points relative to BF16. Quantizing activations alone reduced it by 2.37 points. [Weight and activation ablation](ablation.md)

## Group-size experiment

A separate RoSpike experiment applied encoding at additional locations and varied the number of values sharing a scale. Use these rows to compare group sizes within that experiment. The homepage PPL table reports a separate evaluation of our linear projections.

| Group size | WikiText-2 PPL | C4 PPL | Prefill latency |
|---|---:|---:|---:|
| 32 values | **8.0509** | **10.1171** | 749.8 ms |
| 128 values | 8.5716 | 10.5483 | 441.3 ms |
| One scale per row | 17.6091 | 19.4077 | **326.8 ms** |

Increasing group size from 32 to 128 reduced prefill latency from 749.8 to 441.3 ms and increased PPL on both corpora. Sharing a single scale across an entire row increased PPL further. Our integer projection kernels use groups of 128. [Group-size measurements](../results/group-size/)
