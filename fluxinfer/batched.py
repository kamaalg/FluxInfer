"""Greedy microbatches for offline request queues."""
import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache, KVCache, make_prompt_cache

from .prefix import prefill


def batches(pool, prompts, max_batch, *, pad=False):
    """Group by resident prefix, then optionally by exact length, retaining original indices."""
    if max_batch < 1:
        raise ValueError("Batch size must be positive")
    buckets = {}
    for i in pool.order(prompts):
        key = pool.key(prompts[i]), None if pad else len(prompts[i])
        buckets.setdefault(key, []).append(i)
    for bucket in buckets.values():
        for start in range(0, len(bucket), max_batch):
            yield bucket[start:start+max_batch]


def prepare(pool, prompts):
    """Preserve single-request prefill shapes to minimize FP16 rounding changes."""
    if not prompts or any(not p for p in prompts):
        raise ValueError("Use nonempty prompts")
    forks = []
    for prompt in prompts:
        snapshot = pool.acquire(prompt)
        layers, start = (snapshot.fork(pool.model, prompt) if snapshot else
                         (make_prompt_cache(pool.model), 0))
        if not layers or any(type(layer) is not KVCache for layer in layers):
            raise ValueError("Batching requires standard KVCache layers")
        prefill(pool.model, layers, prompt, start, len(prompt)-1)
        forks.append(layers)
    return forks


def _merge(forks):
    if len(forks) == 1:
        return forks[0]
    if len({group[0].offset for group in forks}) > 1:
        # MLX masks the left padding and tracks each row's own RoPE position.
        return [BatchKVCache.merge(parts) for parts in zip(*forks, strict=True)]
    layers = []
    for parts in zip(*forks, strict=True):
        layer = KVCache()
        offset = parts[0].offset
        if offset:
            # Individual requests can have different amounts of allocated slack.
            layer.state = (mx.concatenate([p.keys[:, :, :offset] for p in parts]),
                           mx.concatenate([p.values[:, :, :offset] for p in parts]), offset)
        layers.append(layer)
    return layers


def batch_decode(pool, prompts, limit, eos=()):
    """Decode a single group with private, disposable KV state."""
    if limit < 1:
        raise ValueError("Use a positive token limit")
    layers = _merge(prepare(pool, prompts))
    x = mx.array([[p[-1]] for p in prompts])
    outputs = [[] for _ in prompts]

    def collect(ids):
        for seq, token in zip(outputs, ids.tolist(), strict=True):
            if not seq or seq[-1] not in eos:
                seq.append(token)
        return all(seq[-1] in eos for seq in outputs)

    pending = None
    for _ in range(limit):
        x = mx.argmax(pool.model(x, cache=layers)[:, -1, :], axis=-1)
        mx.async_eval(x)
        if pending is not None and collect(pending):
            mx.eval(x)
            return outputs
        pending = x
        x = x[:, None]
    collect(pending)
    return outputs


def decode_many(pool, prompts, limit, eos=(), *, max_batch=4, pad=False):
    """Schedule an offline queue and return token lists in original order."""
    outputs = [None] * len(prompts)
    for indices in batches(pool, prompts, max_batch, pad=pad):
        results = batch_decode(pool, [prompts[i] for i in indices], limit, eos)
        for i, output in zip(indices, results, strict=True):
            outputs[i] = output
    return outputs
