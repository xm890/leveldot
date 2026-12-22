# LLaMA-2-7B · Batch 1

## Eager

| Forward (tokens/s) | BF16 | W4A4 explicit | W4A4 optimized | vs BF16 | vs explicit |
|---|---:|---:|---:|---:|---:|
| Prefill | 4,397.21 | 3,991.69 | 5,686.46 | 1.29× | 1.42× |
| Decode | 28.51 | 8.09 | 10.40 | 0.36× | 1.29× |

| Request · 2,048 in / 128 out | Median (s) | Output tokens/s | vs BF16 | vs explicit |
|---|---:|---:|---:|---:|
| BF16 | 4.892 | 26.17 | 1.000× | 3.338× |
| W4A4 explicit | 16.328 | 7.84 | 0.300× | 1.000× |
| W4A4 grouped GEMM | 16.038 | 7.98 | 0.305× | 1.018× |
| W4A4 grouped GEMM + fused GEMV | 12.556 | 10.19 | 0.390× | 1.300× |

## CUDA Graph

| Forward (tokens/s) | BF16 | W4A4 explicit | W4A4 optimized | vs BF16 | vs explicit |
|---|---:|---:|---:|---:|---:|
| Prefill | 4,374.42 | 3,971.95 | 5,698.24 | 1.30× | 1.43× |
| Decode | 46.79 | 22.79 | 67.87 | 1.45× | 2.98× |

| Request · 2,048 in / 128 out | Median (s) | Output tokens/s | vs BF16 | vs explicit |
|---|---:|---:|---:|---:|
| BF16 | 3.549 | 36.07 | 1.000× | 1.840× |
| W4A4 explicit | 6.529 | 19.61 | 0.544× | 1.000× |
| W4A4 grouped GEMM | 6.368 | 20.10 | 0.557× | 1.025× |
| W4A4 grouped GEMM + fused GEMV | 2.669 | 47.96 | 1.330× | 2.446× |

## Seven first-layer projections · CUDA Graph

| Stage (ms) | BF16 | W4A4 explicit | W4A4 optimized | vs BF16 |
|---|---:|---:|---:|---:|
| Prefill | 12.5286 | 13.1425 | 7.9091 | 1.58× |
| Decode | 0.5626 | 1.2052 | 0.3162 | 1.78× |

Split vs fused GEMV · 0.6805 ms / 0.3162 ms = **2.15×**.
