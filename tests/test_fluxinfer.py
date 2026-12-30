import pytest
import mlx.core as mx
from mlx_lm.models.cache import KVCache

from fluxinfer.policy import PromptIndex, Controller
from fluxinfer.engine import decode, verify


def test_overlap_and_recent_continuation():
    idx = PromptIndex([1, 2, 3, 1, 2, 3])
    assert idx.propose(5) == [1, 2, 3, 1, 2]
    idx.extend([7, 1, 2, 3])
    assert idx.propose(2) == [7, 1]
    idx.extend([9])
    assert idx.propose(2) == []


def test_adaptation():
    controller = Controller(8)
    controller.observe(0, 0, 100)
    initial = controller.depth()
    controller.observe(3, 3, 110)
    assert initial < controller.depth() <= 8
    controller.observe(8, 0, 1000)
    assert [controller.depth() for _ in range(4)] == [0]*4
    assert controller.depth() > 0


@pytest.mark.parametrize("accepted", range(5))
def test_all_rejection_positions(accepted):
    draft = [1, 2, 3, 4]
    targets = draft[:accepted] + [0]*(5-accepted)
    assert verify(draft, targets) == (draft[:accepted] + [0], 4-accepted)


class Scripted:
    """The next token depends on absolute cache position, so stale offsets fail."""
    def __init__(self, sequence):
        self.sequence = sequence

    def make_cache(self):
        self.cache = KVCache()
        return [self.cache]

    def __call__(self, x, cache):
        start = cache[0].offset
        data = x[:, None, :, None].astype(mx.float32)
        cache[0].update_and_fetch(data, data)
        ids = self.sequence[start:start+x.shape[1]]
        return mx.eye(12)[mx.array([ids])]


@pytest.mark.parametrize("mode", ["greedy", "adaptive", "fixed"])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_cache_offset_and_eos(mode, limit):
    prompt = [1, 2, 3, 4, 1, 2, 3]
    expected = [4, 1, 2, 7, 8, 9]
    model = Scripted([0]*6 + expected + [0]*12)
    tokens, trace = decode(model, prompt, limit, {9}, mode, 8)
    assert tokens == expected[:limit]
    assert model.cache.offset == len(prompt) + len(tokens) - 1
    if mode == "fixed" and limit == 10:
        assert trace[0]["rollback"] == 6


def test_eos_inside_accepted_run():
    model = Scripted([0]*6 + [4, 1, 2, 3, 4, 1, 2, 3])
    tokens, _ = decode(model, [1, 2, 3, 4, 1, 2, 3], 7, {2}, "fixed")
    assert tokens == [4, 1, 2]
    assert model.cache.offset == 9
