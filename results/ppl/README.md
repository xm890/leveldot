# Language modeling perplexity on LLaMA-2-7B

Both runs used the same checkpoint, input tokens, and RTX 3090. W4A4 replaced all 224 linear projections in the 32 transformer layers. Both models kept the BF16 output head, disabled the KV cache, and scored the observed next token at each position using teacher forcing.

| Dataset | Windows | Tokens per window | Scored targets |
|---|---:|---:|---:|
| WikiText-2 test | 166 | 2,048 | 339,802 |
| C4 English validation | 256 | 2,048 | 524,032 |

Each window starts with a fresh context. We sum the negative log likelihoods of its 2,047 next-token targets. Corpus perplexity is the exponential of the total negative log likelihood divided by the total number of targets. Each result file stores the loss for every window. [WikiText-2 BF16](bf16-wikitext2.json) · [WikiText-2 W4A4](w4a4-wikitext2.json) · [C4 BF16](bf16-c4.json) · [C4 W4A4](w4a4-c4.json)

## Reproduce the evaluation

The manifests record SHA-256 checksums for the input tensors and source files. C4 windows come from the first English validation shard. The manifest includes the sampling seed, document index, and starting position for each window. The evaluation script checks the input fingerprint before scoring. [WikiText-2 input manifest](wikitext2.pt.json) · [C4 input manifest](c4.pt.json) · [Model checksums](../downstream/model.sha256) · [Evaluation script](../../benchmarks/ppl.py)

Run the following commands from the repository root with the matching token tensors. Published PPL comparisons in the project README use the evaluation settings of their respective papers.

```bash
export MODEL=/path/to/llama-2-7b
export TOKEN_DIR=/path/to/test-tokens
for mode in bf16 w4a4; do
  for corpus in wikitext2 c4; do
    python -m benchmarks.ppl "$mode" "$corpus" \
      --tokens "$TOKEN_DIR/$corpus.pt" --out "runs/ppl/$mode-$corpus.json"
  done
done
```
