"""Compare the 128 teacher-forced outputs saved by the three inference paths."""

import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def main():
    names = ["bf16", "ref", "opt"]
    res = {m: json.loads(Path(m + ".json").read_text()) for m in names}
    assert len(set(v["input_sha256"] for v in res.values())) == 1
    x = {
        m: torch.load(m + "_logits.pt", map_location="cpu", weights_only=True).float()
        for m in names
    }
    quality = {}
    for a, b in [("ref", "opt"), ("bf16", "ref"), ("bf16", "opt")]:
        quality[a + "_" + b] = dict(
            top1_agree_count=int((x[a].argmax(-1) == x[b].argmax(-1)).sum()),
            count=x[a].shape[0],
            mean_cos=float(F.cosine_similarity(x[a], x[b]).mean()),
            max_abs=float((x[a] - x[b]).abs().max()),
        )
    scores = {}
    for k in ["eager", "graph"]:
        for p in ["prefill", "decode"]:
            v = [res[m][k][p + "_tokens_s"] for m in names]
            scores[k + "_" + p] = dict(zip(names, v))
            for u, d in [(2, 0), (2, 1), (1, 0)]:
                scores[k + "_" + p][names[u] + "_over_" + names[d]] = v[u] / v[d]
    metrics = {
        "scores": scores,
        "logit_comparison": quality,
        "nll": {m: res[m]["nll_teacher_forced"] for m in names},
    }
    print(json.dumps(metrics, indent=2))
    Path("summary.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    with open("rounds.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "path",
                "stage",
                "mode",
                "round",
                "milliseconds_per_run_or_decode_token",
                "tokens_per_second",
            ]
        )
        for k in ["eager", "graph"]:
            for p in ["prefill", "decode"]:
                for m in names:
                    for i, t in enumerate(
                        res[m][k]["prefill_ms" if p == "prefill" else "decode_ms_per_token"]
                    ):
                        writer.writerow(
                            [
                                k,
                                p,
                                m,
                                i + 1,
                                t,
                                1000 * (res[m]["prefill"] if p == "prefill" else 1) / t,
                            ]
                        )


if __name__ == "__main__":
    main()
