"""Check padded cache storage against MLX-LM across append boundaries."""
import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache, KVCache
import pytest

from fluxinfer.batched import _merge


@pytest.mark.parametrize("end", [255, 256, 257])
def test_padded_merge_matches_native_and_reserves_first_append(end):
    forks = []
    for row, length in enumerate([0, end - 2, end, 1]):
        layers = []
        for index in range(2):
            layer = KVCache()
            if length:
                # Distinct K/V widths and unused capacity in every source.
                value = 10 * row + index
                layer.update_and_fetch(mx.full((1, 2, length, 3), value),
                                       mx.full((1, 2, length, 4), -value))
            layers.append(layer)
        forks.append(layers)

    merged = _merge(forks)
    for layer, parts in zip(merged, zip(*forks, strict=True), strict=True):
        native = BatchKVCache.merge(parts)
        capacity = layer.keys.shape[2]
        assert capacity > end
        for count in (1, layer.step - 1, 1):
            k = mx.full((len(forks), 2, count, 3), 101)
            v = mx.full((len(forks), 2, count, 4), 102)
            layer.update_and_fetch(k, v)
            native.update_and_fetch(k, v)
            assert layer.size() == native.size()
            if layer.size() == end + 1:
                assert layer.keys.shape[2] == layer.values.shape[2] == capacity
            for actual, expected in zip(layer.state[:-1], native.state[:-1], strict=True):
                assert mx.array_equal(actual, expected).item()


def _fork(length, value):
    layers = []
    for j in range(2):
        layer = KVCache()
        if length:
            layer.update_and_fetch(mx.full((1, 2, length, 3), value+j),
                                   mx.full((1, 2, length, 4), -value-j))
        layers.append(layer)
    return layers


@pytest.mark.parametrize("lengths", [[12, 12, 12, 12], [0, 12, 9, 12], [5, 12, 12, 12]])
def test_replace_nonadjacent_rows_matches_full_merge(lengths):
    from fluxinfer.batched import _replace_rows

    before = [_fork(n, i+10) for i, n in enumerate([8, 12, 11, 12])]
    layers = _merge(before)
    incoming = [_fork(lengths[0], 2), _fork(lengths[2], 3)]
    control = _merge([incoming[0], before[1], incoming[1], before[3]])
    assert _replace_rows(layers, [0, 2], incoming, lengths)
    for layer, expected in zip(layers, control, strict=True):
        assert type(layer) is type(expected)
        assert layer.size() == expected.size()
        if isinstance(layer, BatchKVCache):
            assert layer.offset.tolist() == lengths
            assert layer.left_padding.tolist() == expected.left_padding.tolist()
        for n in [1, 255, 1]:
            k = mx.full((4, 2, n, 3), 51)
            v = mx.full((4, 2, n, 4), 52)
            actual_pair = layer.update_and_fetch(k, v)
            expected_pair = expected.update_and_fetch(k, v)
            for a, b in zip(actual_pair, expected_pair, strict=True):
                assert mx.array_equal(a, b).item()


@pytest.mark.parametrize("old,new", [
    ([4, 5], 6),       # incoming history grows
    ([4, 6], 5),       # longest departs
    ([258, 255], 1),   # padding exceeds one allocation step
    ([12, 12], 10),    # equal-length merge has no spare capacity yet
])
def test_replacement_fallback_keeps_original_state(old, new):
    from fluxinfer.batched import _replace_rows

    layers = _merge([_fork(n, i+1) for i, n in enumerate(old)])
    original = [layer.state for layer in layers]
    assert not _replace_rows(layers, [1], [_fork(new, 3)], [old[0], new])
    for layer, saved in zip(layers, original, strict=True):
        assert layer.keys is saved[0] and layer.values is saved[1]


@pytest.mark.parametrize("reserve", [1, 32, 64, 128, 256, 300])
def test_bounded_padded_reserve_grows_without_changing_live_state(reserve):
    forks = [_fork(n, i+1) for i, n in enumerate([253, 256, 258])]
    compact = _merge(forks, reserve=reserve)
    full = _merge(forks)
    for layer, reference in zip(compact, full, strict=True):
        spare = min(reserve, layer.step)
        assert layer.keys.shape[2] == layer.values.shape[2] == 258 + spare
        for count in (spare, 1):
            k = mx.full((3, 2, count, 3), 8)
            v = mx.full((3, 2, count, 4), 9)
            result = layer.update_and_fetch(k, v)
            expected = reference.update_and_fetch(k, v)
            assert layer.size() == reference.size()
            assert layer.offset.tolist() == reference.offset.tolist()
            assert layer.left_padding.tolist() == reference.left_padding.tolist()
            for a, b in zip(result, expected, strict=True):
                assert mx.array_equal(a, b).item()
