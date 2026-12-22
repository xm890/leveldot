# From 4-bit codes to an integer linear projection

A linear projection consumes a row of activations and a row of weights for every output element. Our encoder gives each row its own scales while keeping the set of integer codes common to both operands. The kernels can then use integer products and share scale multiplications across values. [Method overview](../README.md#quantization-and-inference)

## Encode a group

Split each row along the input dimension into groups of 128. For a group with largest absolute value `amax`, use `clip = 1.0` for weights and `clip = 0.9` for activations. The floor in the scale calculation gives an all-zero group a valid denominator. [Encoder implementation](../w4a4/kernels/int8gemm.py)

```text
theta = max(clip × amax / 0.75, 1e-8)
scale = theta / 16
reconstructed value = signed integer code × scale
```

The integer code magnitudes are **0, 1, 2, 3, 4, 6, 8, and 12**. The encoder selects a power-of-two interval from the normalized magnitude, rounds within that interval with ties to even, and restores the sign. The largest reconstructed magnitude is 12 times the group scale. We store a sign bit and a three-bit magnitude index in each packed weight. [Element magnitude specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/#page=10)

For a weight group with `amax = 3`, the scale is 0.25. Two adjacent weights illustrate both code selection and byte packing.

| Input weight | Signed integer code | Sign and index | Reconstructed weight |
|---:|---:|---|---:|
| 1.43 | 6 | `0 101` | 1.50 |
| −0.54 | −2 | `1 010` | −0.50 |

The first weight occupies the low nibble and the second the high nibble, producing `0xA5`. The decoder extracts the indexed magnitude from the constant `0xC8643210` and applies the sign in registers. A group occupies 64 bytes of packed weights plus four bytes for its FP32 scale, or 4.25 bits per weight. Prefill also keeps expanded INT8 codes. [Weight packing and decoding](../w4a4/kernels/gemv.py)

## Prefill: scale each group sum once

For activation row *m* and weight row *n*, each pair of group scales factors out of the inner dot product.

$$
Y_{mn} = \sum_g s^A_{mg}\,s^W_{ng}
\left(\sum_{k \in g} C^A_{mk} C^W_{nk}\right).
$$

For example, take weight codes `[6, −2]` with scale 0.25 and activation codes `[4, 8]` with scale 0.125. If all other products are zero, the group contributes 0.25 to the output.

```text
Integer dot product     4 × 6 + 8 × (−2) = 8
Scale the partial sum   8 × 0.125 × 0.25 = 0.25
Reconstructed check     0.5 × 1.5 + 1.0 × (−0.5) = 0.25
```

A group dot product has absolute value at most `128 × 12 × 12 = 18,432`. The kernel uses INT8 inputs and INT32 accumulation, combines scaled groups in FP32, and writes BF16 output. The explicit-dequantization baseline rounds the operands to BF16 before multiplication.

## Decode: combine unpacking and multiplication

The single-row kernel loads packed weights and activation codes, decodes two weights per byte, and forms a pair of integer products. It scales each pair sum, accumulates in FP32 registers, then reduces each output row and writes the BF16 result. This ordering avoids materializing a decoded weight matrix.

The first-layer benchmark compares the fused kernel with an integer GEMV that writes out two unpacked integer tensors. Holding the arithmetic fixed isolates the effect of fusion. [Projection benchmark](../benchmarks/projections.py) · [Measured results](benchmark-summary.md)
