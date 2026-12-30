import pytest

from fluxinfer.engine import decode
from fluxinfer.prefix import BLOCK, PrefixPool
from fluxinfer.queue import run
from test_fluxinfer import Scripted
from test_prefix import HistoryModel


def document(n, query=1):
    return [n] * BLOCK + [query]


def test_recency_exact_keys_and_resident_priority():
    model = HistoryModel([])
    pool = PrefixPool(model, BLOCK, BLOCK * 8 * 2)
    a, b, c = map(document, [1, 2, 3])
    first = pool.acquire(a)
    second = pool.acquire(b)
    assert pool.acquire(document(1, 8)) is first
    pool.acquire(c)
    assert (pool.hits, pool.misses, pool.evictions) == (1, 3, 1)
    assert list(pool.order([b, a, c, b, document(1, 7)])) == [1, 4, 2, 0, 3]
    assert pool.acquire(b) is not second
    assert pool.nbytes == pool.max_bytes
    assert pool.acquire(b[:-2] + [5, 1]) is not second
    assert pool.misses == 5


def test_bypass_and_oversized_snapshots():
    model = HistoryModel([])
    for length, budget in [(0, 1), (BLOCK-1, 1), (BLOCK, 0)]:
        with pytest.raises(ValueError):
            PrefixPool(model, length, budget)
    pool = PrefixPool(model, BLOCK, 1)
    assert pool.acquire([1] * BLOCK) is None
    for _ in range(2):
        snapshot = pool.acquire(document(2))
        assert snapshot.fork(model, document(2))[1] == BLOCK
    assert (pool.nbytes, pool.misses, pool.evictions) == (0, 2, 0)


def test_queue_restores_input_order_and_isolates_histories():
    model = HistoryModel([])
    prompts = [document(3), document(2), [3, 1], document(3, 7)]
    expected = [decode(model, p, 4, mode="greedy")[0] for p in prompts]
    pool = PrefixPool(model, BLOCK, BLOCK * 8)
    actual, stats = run(model, prompts, 4, (), pool, "pipeline")
    assert actual == expected
    assert (stats["hits"], stats["misses"], stats["evictions"]) == (1, 2, 1)


@pytest.mark.parametrize("limit,eos,expected", [
    (1, (), [1]), (5, {1}, [1]), (5, {3}, [1, 2, 3]), (4, (), [1, 2, 3, 4]),
])
def test_pipeline_lookahead_and_first_token_time(limit, eos, expected):
    model = Scripted([1, 2, 3, 4, 5])
    stats = {}
    tokens, trace = decode(model, [0], limit, eos, "pipeline", metrics=stats)
    assert tokens == expected
    assert model.cache.offset == len(tokens)
    assert stats["reused_tokens"] == 0
    assert stats["first_token_ms"] >= 0
    assert trace[0]["committed"] == len(tokens)


def test_microbatches_lengths_order_bypass_and_eos():
    import mlx.core as mx
    from fluxinfer.batched import batches, decode_many

    class CountingModel(Scripted):
        def __call__(self, x, cache):
            data = x[:, None, :, None].astype(mx.float32)
            keys, _ = cache[0].update_and_fetch(data, data)
            # Include the full history to catch cache mixups across rows.
            ids = mx.cumsum(keys[:, 0, :, 0].astype(mx.int32), axis=1)[:, -x.shape[1]:]
            return mx.eye(12)[(ids + 1) % 12]

    model = CountingModel([])
    inputs = [document(3, 5), [1], [4], document(3, 1), document(2, 3),
              document(3, 4), document(3, 7) + [1], [1, 4], [3, 1]]
    pool = PrefixPool(model, BLOCK, BLOCK * 8)
    assert list(batches(pool, inputs, 2)) == [[0, 3], [5], [6], [1, 2], [7, 8], [4]]
    expected = [decode(model, p, 7, {2}, "greedy")[0] for p in inputs]
    assert len(expected[1]) == 1 and len(expected[2]) > 1
    assert decode_many(pool, inputs, 7, {2}, max_batch=2) == expected
    assert decode_many(pool, inputs, 7, {2}, max_batch=4) == expected
    assert decode_many(pool, inputs, 7, {2}, max_batch=4, pad=True) == expected
    assert decode_many(pool, inputs, 1) == [seq[:1] for seq in expected]


def test_microbatch_invalid_sizes():
    from fluxinfer.batched import batch_decode, decode_many

    pool = PrefixPool(HistoryModel([]), BLOCK, 1)
    with pytest.raises(ValueError):
        decode_many(pool, [[1]], 8, max_batch=0)
    for prompts, limit in [([], 2), ([[1], []], 2), ([[1]], 0), ([[]], 2)]:
        with pytest.raises(ValueError):
            batch_decode(pool, prompts, limit)
