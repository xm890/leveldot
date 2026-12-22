"""Optional two-GPU HellaSwag scheduling for lm-eval 0.4.2, preserving batch shapes."""

import hashlib
import json
import time
from collections import defaultdict

from .tasks import save


def token_batches(requests, batch_size):
    # Same grouping and ordering as the pinned HFLM. Keep all requests with a
    # shared context + all-but-last completion tokens on the same worker.
    groups = defaultdict(list)
    for i, (_, ctx, answer) in enumerate(requests):
        groups[tuple(ctx + answer[:-1])].append(i)

    def key(ids):
        _, ctx, answer = requests[ids[0]]
        return (-len(ctx + answer), tuple(ctx + answer))

    sorted_groups = sorted(groups.values(), key=key)
    return [
        sorted_groups[j : j + batch_size] for j in range(0, len(sorted_groups), batch_size)
    ]


def split_hellaswag(lm, role, prefix):
    if not lm.logits_cache or lm.batch_size != 16:
        raise ValueError("Use default context caching and a batch size of 16")
    path = prefix.with_suffix(".helper-scores")
    original = lm._loglikelihood_tokens

    def run(requests, disable_tqdm=False, override_bs=None):
        if len(requests) <= 16:
            return original(requests, disable_tqdm=disable_tqdm, override_bs=override_bs)
        if len(requests) != 40168 or override_bs:
            raise ValueError("Unexpected HellaSwag inputs")
        batches = token_batches(requests, 16)
        take = [b for i, b in enumerate(batches) if (i % 5 < 2) == (role == "helper")]
        indices = sorted(j for chunk in take for group in chunk for j in group)
        subset = [requests[j] for j in indices]
        # Re-grouping and sorting the subset must preserve each whole batch.
        check = [
            [[indices[j] for j in group] for group in chunk]
            for chunk in token_batches(subset, 16)
        ]
        assert check == take
        digest = hashlib.sha256()
        for _, context, answer in requests:
            digest.update(json.dumps([context, answer]).encode())
        mark = digest.hexdigest()
        print("Partition", role, len(indices), len(take), mark, flush=True)
        answers = original(subset, disable_tqdm=disable_tqdm)
        assert len(answers) == len(indices)
        if role == "helper":
            save(path, {"digest": mark, "indices": indices, "scores": answers})
            print("Saved complete helper batches", flush=True)
            raise SystemExit(0)
        until = time.monotonic() + 1800
        while not path.is_file() and time.monotonic() < until:
            time.sleep(2)
        helper = json.loads(path.read_text())
        if helper["digest"] != mark:
            raise ValueError("Different tokenized inputs on helper")
        all_scores = [None] * len(requests)
        for keys, values in ((indices, answers), (helper["indices"], helper["scores"])):
            assert len(keys) == len(values)
            for i, value in zip(keys, values):
                if all_scores[i] is not None:
                    raise ValueError("Duplicate choice score")
                all_scores[i] = tuple(value)
        if any(v is None for v in all_scores):
            raise ValueError("Missing choice score")
        print("Reassembled", len(all_scores), "scores", flush=True)
        return all_scores

    lm._loglikelihood_tokens = run
