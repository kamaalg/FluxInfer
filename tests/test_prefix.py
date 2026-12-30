import mlx.core as mx
import pytest

from fluxinfer.engine import decode
from fluxinfer.prefix import BLOCK, PrefixCache
from test_fluxinfer import Scripted


class HistoryModel(Scripted):
    """Each token depends on every previous input, including the cached prefix."""
    def __call__(self, x, cache):
        data = x[:, None, :, None].astype(mx.float32)
        keys, _ = cache[0].update_and_fetch(data, data)
        predictions = mx.cumsum(keys.reshape(-1).astype(mx.int32))[-x.size:] % 12
        return mx.eye(12)[predictions[None, :]]


def test_reuse_isolated_forks_partial_hits_and_misses():
    model = HistoryModel([])
    original = [i % 11 for i in range(2*BLOCK)]
    snapshot = PrefixCache(model, original)
    assert snapshot.nbytes == 2 * 4 * len(original)
    for prompt, expected in [
        (original+[2, 3], 2*BLOCK),
        (original+[7, 8], 2*BLOCK),
        (original, BLOCK),
        (original[:BLOCK]+[9]*BLOCK+[0], BLOCK),
        ([11]+original[1:]+[3], 0),
        (original+[2, 3], 2*BLOCK),
        ([2], 0),
    ]:
        stats = {}
        baseline = decode(model, prompt, 8, mode="fixed")[0]
        cached = decode(model, prompt, 8, mode="fixed", prefix=snapshot, metrics=stats)[0]
        assert cached == baseline
        assert stats["reused_tokens"] == expected
        assert stats["first_token_ms"] >= 0
        assert model.cache.offset == len(prompt)+7


def test_rejects_short_prefix_and_wrong_model():
    model = HistoryModel([])
    with pytest.raises(ValueError, match="at least"):
        PrefixCache(model, [1]*(BLOCK-1))
    cache = PrefixCache(model, [2]*BLOCK)
    with pytest.raises(ValueError, match="different model"):
        cache.fork(HistoryModel([]), [2]*BLOCK)


def test_interleaved_cache_branches_are_independent():
    model = HistoryModel([])
    document = [3] * BLOCK
    cache = PrefixCache(model, document)
    a, _ = cache.fork(model, document+[1])
    b, _ = cache.fork(model, document+[2])
    model(mx.array([[1, 2, 3]]), cache=a)
    model(mx.array([[7, 8]]), cache=b)
    a[0].trim(2)
    model(mx.array([[4]]), cache=a)
    assert a[0].keys[0, 0, BLOCK:BLOCK+2, 0].tolist() == [1, 4]
    assert b[0].keys[0, 0, BLOCK:BLOCK+2, 0].tolist() == [7, 8]
    fresh, _ = cache.fork(model, document+[9])
    assert fresh[0].offset == BLOCK
    assert fresh[0].keys[0, 0, :, 0].tolist() == document


def test_rejects_incompatible_cache():
    from mlx_lm.models.cache import RotatingKVCache

    class Rotating(HistoryModel):
        def make_cache(self):
            return [RotatingKVCache(max_size=256)]

    with pytest.raises(ValueError, match="standard MLX"):
        PrefixCache(Rotating([]), [0] * BLOCK)
