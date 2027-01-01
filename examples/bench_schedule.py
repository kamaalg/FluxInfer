"""Time CPU batch planning in isolation, without model loading, prefill or decoding."""
import json
import platform
from statistics import median
from time import perf_counter_ns

from fluxinfer.batched import batches
from fluxinfer.prefix import PrefixPool


def two_pass(pool, prompts, max_batch, *, pad):
    """Reproduce eafcaad's resident-first ordering and second prefix lookup."""
    groups = {}
    for i, prompt in enumerate(prompts):
        groups.setdefault(pool.key(prompt), []).append(i)
    buckets = {}
    for prefix in sorted(groups, key=lambda key: key not in pool._entries):
        for i in groups[prefix]:
            key = pool.key(prompts[i]), None if pad else len(prompts[i])
            buckets.setdefault(key, []).append(i)
    for bucket in buckets.values():
        for start in range(0, len(bucket), max_batch):
            yield bucket[start:start+max_batch]


def benchmark(pad, documents=64, queries=16, prefix=1536, max_batch=6, repeats=15):
    pool = PrefixPool(None, prefix, 120 * 2**20)
    docs = [[(i * 17 + j) % 49152 for j in range(prefix)] for i in range(documents)]
    prompts = [doc + [q] * (44 + q % 7) for q in range(queries) for doc in docs]
    methods = [two_pass, batches]
    samples = {fn.__name__: [] for fn in methods}
    expected = list(two_pass(pool, prompts, max_batch, pad=pad))
    for trial in range(repeats + 1):
        for fn in methods[::1 if trial % 2 == 0 else -1]:
            start = perf_counter_ns()
            result = list(fn(pool, prompts, max_batch, pad=pad))
            elapsed = (perf_counter_ns() - start) / 1e6
            if result != expected:
                raise RuntimeError("Batch membership or order changed")
            if trial:
                samples[fn.__name__].append(elapsed)
            del result
    return dict(documents=documents, queries=queries, prefix=prefix, max_batch=max_batch,
                pad=pad, requests=len(prompts), groups=len(expected), order_match=True,
                median_ms={k: median(v) for k, v in samples.items()}, samples_ms=samples)


if __name__ == "__main__":
    print(json.dumps(dict(measurement="CPU batch planning only", python=platform.python_version(),
                          baseline="eafcaad two-pass grouping", results=[benchmark(False),
                                                                       benchmark(True)]), indent=2))
