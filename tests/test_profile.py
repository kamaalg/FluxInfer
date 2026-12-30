import pytest

from fluxinfer.policy import CostPolicy
from fluxinfer.engine import decode
from fluxinfer.profile import calibrate
from test_fluxinfer import Scripted


PROFILE = {
    "verify_ns": [100, 110, 115, 120],
    "draft_ns": [0, 20, 40, 60],
    "gaps": [1, 8, 32],
    "catch_up_ns": [20, 25, 300],
}


def test_policy_prices_catch_up_and_caps_depth():
    p = CostPolicy(PROFILE)
    assert p.choose(3, False, 1)[1:] == ("neural", 3)
    assert p.choose(1, False, 2)[1:] == ("neural", 1)
    assert p.choose(3, True, 1)[1:] == ("lookup", 3)
    assert p.choose(3, False, 9)[1:] == ("greedy", 0)
    assert p.choose(3, False, 33)[1:] == ("greedy", 0)
    assert p.choose(0, True, 1)[1:] == ("greedy", 0)


def test_first_rejection_censors_remaining_guesses():
    p = CostPolicy(PROFILE)
    p.observe("neural", 3, 1)
    assert p.counts["neural"] == [4, 2]
    for _ in range(20):
        p.observe("neural", 3, 0)
    assert p.choose(3, False, 1)[1] == "greedy"
    assert p.choose(3, True, 1)[1] == "lookup"


def test_profile_rewinds_caches():
    target = Scripted([1]*200)
    draft = Scripted([1]*200)
    report = calibrate(target, draft, 2, repeats=2)
    assert target.cache.offset == draft.cache.offset == 32
    assert len(report["verify_ns"]) == len(report["draft_ns"]) == 3
    assert min(report["catch_up_ns"]) > 0


def test_calibrated_mismatch_and_eos():
    target = Scripted(list(range(1, 11)))
    draft = Scripted([1, 2, 8, 4, 5, 6, 7, 8, 9, 10])
    ids, trace = decode(target, [0], 10, {6}, "calibrated", 3, draft, PROFILE)
    assert ids == [1, 2, 3, 4, 5, 6]
    assert trace[0]["draft_rollback"] == 1
    assert trace[0]["source"] == "neural"
    assert all(t["predicted_ns_per_token"] > 0 for t in trace)
    with pytest.raises(ValueError, match="timing profile"):
        decode(target, [0], 2, mode="calibrated", draft_model=draft)


def test_near_tie_rebuilds_cache_and_switches_to_greedy():
    import mlx.core as mx

    class BatchSensitive(Scripted):
        def __call__(self, x, cache):
            y = super().__call__(x, cache)
            if x.size > 1 and cache[0].offset > 5:
                # Previous block had high margins. In this block a second
                # candidate barely overtakes the single-token winner.
                y[0, 0, 11] = 1.125
            return y

    target = BatchSensitive(list(range(1, 11)))
    draft = Scripted(list(range(1, 11)))
    ids, trace = decode(target, [0], 10, mode="neural", depth=3, draft_model=draft)
    assert ids == list(range(1, 11))
    assert trace[1]["replayed"] == 5
    assert all(t["source"] == "greedy" for t in trace[2:])
    assert target.cache.offset == 10
    assert target.cache.state[0][:, :, :10, :].reshape(-1).tolist() == list(range(10))
