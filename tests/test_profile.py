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


def test_guarded_policy_preserves_fast_drafts_and_rejects_marginal_ones():
    from fluxinfer.policy import GuardedPolicy
    policy = GuardedPolicy(dict(PROFILE, catch_up_ns=[20, 35, 300]))
    assert policy.choose(3, False, 1)[1] == "neural"
    assert policy.choose(3, True, 1)[1] == "lookup"
    assert policy.choose(1, False, 8)[1] == "greedy"


@pytest.mark.parametrize("limit,eos", [(1, 3), (2, 3), (9, 2), (9, 5), (9, 9), (9, 11)])
def test_guarded_tail_stops_and_restores_cache(limit, eos):
    target = Scripted(list(range(1, 12)))
    draft = Scripted(list(range(1, 12)))
    profile = dict(PROFILE, draft_ns=[0, 200, 400, 600])
    ids, trace = decode(target, [0], limit, {eos}, "guarded", 3, draft, profile)
    assert ids == list(range(1, min(limit, eos)+1))
    assert target.cache.offset == len(ids)
    assert sum(t["committed"] for t in trace) == len(ids)-1
    if limit > 1:
        assert trace[0]["source"] == "pipeline"


def test_profile_reuse_and_mismatch(tmp_path):
    from fluxinfer.profile import load_or_calibrate

    path = tmp_path / "profile.json"
    identity = dict(depth=3, precision="fp16")
    timings = dict(PROFILE, gaps=[1, 2, 8, 32, 128], catch_up_ns=[20, 21, 25, 300, 400])
    assert load_or_calibrate(path, identity, lambda: timings) == (timings, False)
    assert load_or_calibrate(path, identity, None) == (timings, True)
    with pytest.raises(ValueError, match="does not match"):
        load_or_calibrate(path, dict(identity, depth=4), None)
    assert load_or_calibrate(path, identity, None) == (timings, True)


def test_profile_rejects_nonfinite_timings(tmp_path):
    import json
    from fluxinfer.profile import load_or_calibrate

    cache = tmp_path / "bad.json"
    profile = dict(PROFILE, gaps=[1, 2, 8, 32, 128], catch_up_ns=[1, 2, 3, 4, float("nan")])
    cache.write_text(json.dumps(dict(identity={"depth": 3}, profile=profile)))
    with pytest.raises(ValueError, match="Invalid timing"):
        load_or_calibrate(cache, {"depth": 3}, None)


def test_replay_checks_prior_tokens_across_chunks():
    from fluxinfer.engine import replay_suffix

    target = Scripted([1]*40)
    cache = target.make_cache()
    import mlx.core as mx
    target(mx.array([[1]*35]), cache)
    assert replay_suffix(target, cache, [1]*33, 1, 3) == 1
    assert target.cache.offset == 33
    with pytest.raises(RuntimeError, match="diverged at 19"):
        replay_suffix(target, cache, [1]*19 + [2] + [1]*13, 1, 1)
