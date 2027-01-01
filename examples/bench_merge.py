"""Compare padded KV packing plus the first append on synthetic FP16 histories."""
import json
from importlib.metadata import version
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache, KVCache

from fluxinfer.batched import _merge


def benchmark(prefix, repeats=15):
    # SmolLM2-360M has 32 layers with five 64-dimensional KV heads.
    lengths = [prefix + n for n in (43, 45, 49, 47, 44, 46)]
    forks = []
    for length in lengths:
        layers = []
        for _ in range(32):
            layer = KVCache()
            shape = (1, 5, prefix + layer.step, 64)
            layer.state = (mx.random.normal(shape, dtype=mx.float16),
                           mx.random.normal(shape, dtype=mx.float16), length)
            layers.append(layer)
        mx.eval([layer.state for layer in layers])
        forks.append(layers)
    token = mx.ones((len(lengths), 5, 1, 64), dtype=mx.float16)
    mx.eval(token)

    def baseline(rows):
        return [BatchKVCache.merge(parts) for parts in zip(*rows, strict=True)]

    def pack(fn):
        layers = fn(forks)
        for layer in layers:
            layer.update_and_fetch(token, token)
        mx.eval([layer.state for layer in layers])
        mx.synchronize()
        return layers

    def check_warmup():
        for actual, expected in zip(pack(_merge), pack(baseline), strict=True):
            if actual.size() != expected.size() or not all(
                mx.array_equal(a, b).item()
                for a, b in zip(actual.state[:-1], expected.state[:-1], strict=True)
            ):
                raise RuntimeError("Merged cache differs from MLX-LM")

    check_warmup()
    methods = [baseline, _merge]
    samples = {fn.__name__: [] for fn in methods}
    for trial in range(repeats):
        for fn in methods[::1 if trial % 2 == 0 else -1]:
            start = perf_counter_ns()
            layers = pack(fn)
            samples[fn.__name__].append((perf_counter_ns() - start) / 1e6)
            del layers
    return dict(lengths=lengths, state_match=True,
                median_ms={k: median(v) for k, v in samples.items()},
                samples_ms=samples)


if __name__ == "__main__":
    mx.random.seed(42)
    print(json.dumps(dict(device=mx.device_info()["device_name"],
                          mlx=version("mlx"), mlx_lm=version("mlx-lm"),
                          measurement="Padded FP16 KV merge and first append only",
                          results=[benchmark(n) for n in (512, 1536)]), indent=2))
