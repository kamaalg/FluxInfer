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


class PositionModel(Scripted):
    """Make the next ID depend on every token and its absolute position."""

    def __call__(self, x, cache):
        import mlx.core as mx
        from mlx_lm.models.cache import BatchKVCache

        layer = cache[0]
        offsets = layer.offset if isinstance(layer, BatchKVCache) else mx.array([layer.offset])
        pos = offsets[:, None] + mx.arange(1, x.shape[1] + 1)
        data = (x.astype(mx.int32) + 1) * pos
        kv = data[:, None, :, None].astype(mx.float32)
        keys, _ = layer.update_and_fetch(kv, kv)
        ids = mx.cumsum(keys[:, 0, :, 0].astype(mx.int32), axis=1)[:, -x.shape[1]:]
        return mx.eye(31)[(ids + 7 * pos + 11) % 31]


@pytest.mark.parametrize("width", [1, 2, 4, 12])
def test_refill_preserves_positions_on_eos_and_growth(width):
    from fluxinfer.batched import decode_many

    model = PositionModel([])
    prompts = [[3], [6], [3, 4], [1]*255, [2]*257, [2], [1, 2, 3], [2, 6], [1]]
    caps = [8, 8, 1, 4, 3, 2, 5, 5, 6]
    eos = {22, 0}
    expected = [decode(model, p, n, eos, "greedy")[0] for p, n in zip(prompts, caps)]
    assert expected[0] == [22] and len(expected[1]) > 1
    pool = PrefixPool(model, BLOCK, 1)
    for continuous in [True, False]:
        actual = decode_many(pool, prompts, caps, eos, max_batch=width, pad=True,
                             continuous=continuous)
        assert actual == expected
    assert decode_many(pool, prompts, 3, set(range(31)), max_batch=width,
                       continuous=True) == [row[:1] for row in expected]


def test_continuous_and_native_queues_with_evictions():
    model = PositionModel([])
    inputs = [document(d, j) + [1]*(j % 3) for j in range(12) for d in range(1, 5)]
    caps = [n for n in (4, 8, 12, 24)*3 for _ in range(4)]
    expected = [decode(model, p, n, (), "greedy")[0] for p, n in zip(inputs, caps)]
    records = {}
    for mode in ["flux_batch", "flux_continuous", "native_continuous", "native_batch"]:
        pool = PrefixPool(model, BLOCK, BLOCK * 8 * 2)
        output, record = run(model, inputs, caps, (), pool, mode, max_batch=6, pad=True)
        assert output == expected
        assert (pool.hits, pool.misses, pool.evictions) == (44, 4, 2)
        assert pool.nbytes == pool.max_bytes
        assert record["output_tokens"] == 576
        records[mode] = record
    assert records["flux_continuous"]["refills"] == 8
    assert records["flux_continuous"]["decode_steps"] == 576 // 6
    assert records["flux_batch"]["decode_steps"] == 192
    assert records["native_continuous"]["generation_steps"] == 576 // 6


def test_continuous_reuse_nonadjacent_eos_keeps_request_ids():
    from fluxinfer.batched import decode_many
    from fluxinfer.queue import ScoreProbe

    model = PositionModel([])
    prompts = [[3], [5], [3], [4], [1, 0], [2]]
    caps = [8, 8, 8, 8, 3, 2]
    eos = {22}
    expected = [decode(model, p, cap, eos, "greedy")[0] for p, cap in zip(prompts, caps)]
    assert expected[0] == expected[2] == [22]
    for reuse in [True, False]:
        pool = PrefixPool(model, BLOCK, 1)
        metrics = {}
        probes = {i: ScoreProbe(len(row)-1) for i, row in enumerate(expected)}
        result = decode_many(pool, prompts, caps, eos, max_batch=4, continuous=True,
                             probes=probes, reuse_rows=reuse, metrics=metrics)
        assert result == expected
        assert metrics["reused_refills"] == int(reuse)
        for i, probe in probes.items():
            assert probe.scores.argmax().item() == expected[i][-1]
