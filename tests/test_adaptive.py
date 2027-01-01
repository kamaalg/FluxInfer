import pytest

from fluxinfer.batched import decode_many
from fluxinfer.engine import decode
from fluxinfer.prefix import BLOCK, PrefixPool, finish
from fluxinfer.scheduling import AdaptiveScheduler
from test_pool import PositionModel


def test_costs_and_recent_stops_change_selection():
    pool = PrefixPool(None, BLOCK, 1)
    inputs = [[i] for i in range(4)]
    policy = AdaptiveScheduler(step_ms=1, refill_ms=1)
    assert policy.plan(pool, inputs, [10]*4, 2)["schedule"] == "fixed"
    caps = [10, 2, 10, 2]
    plan = policy.plan(pool, inputs, caps, 2)
    assert (plan["fixed_steps"], plan["continuous_steps"]) == (20, 12)
    caps = [10, 3, 6, 2]
    assert policy.plan(pool, inputs, caps, 2)["schedule"] == "continuous"
    slow = AdaptiveScheduler(step_ms=1, refill_ms=100)
    assert slow.plan(pool, inputs, caps, 2)["schedule"] == "fixed"
    policy.observe([[1]*10, [1], [1]*10, [1]], [10]*4, 20, 10, [{"merge_ms": .1}])
    assert policy.step_ms == 1.25 and policy.refill_ms == .1
    assert policy.plan(pool, inputs, [10]*4, 2)["schedule"] == "continuous"


def test_partial_prefix_is_private_even_during_replay():
    pool = PrefixPool(PositionModel([]), 2*BLOCK, 2*BLOCK*8)
    p = [1]*(2*BLOCK)+[3]
    work = pool.acquire_steps(p)
    assert next(work) == BLOCK
    assert pool.nbytes == 0 and not pool._entries
    original = pool.acquire(p)
    assert finish(work) is original
    assert pool.nbytes == original.nbytes and pool.evictions == 0


@pytest.mark.parametrize("prefix", [BLOCK, 2*BLOCK])
@pytest.mark.parametrize("cap", [2, 3, 9])
def test_chunked_prefill_interleaves_and_drains_incomplete_work(prefix, cap):
    class Recording(PositionModel):
        def __init__(self):
            super().__init__([])
            self.calls = []

        def __call__(self, x, cache):
            self.calls.append(tuple(x.shape))
            return super().__call__(x, cache)

    model = Recording()
    inputs = [[2], [6], [3]*(2*BLOCK)+[1, 4], [3]*(2*BLOCK)+[4], [5]*prefix+[1]]
    caps = [12, cap, 3, 1, 1]
    expected = [decode(model, p, n, (), "greedy")[0] for p, n in zip(inputs, caps)]
    pool = PrefixPool(model, prefix, prefix*8)
    model.calls.clear()
    stats = {}
    output = decode_many(pool, inputs, caps, continuous=True, max_batch=2,
                         chunked_prefill=True, metrics=stats)
    assert output == expected
    first = model.calls.index((1, BLOCK))
    if cap >= 3:
        assert model.calls[first-1] == model.calls[first+1] == (2, 1)
        assert stats["staged_tokens"] >= BLOCK
    assert len(stats["first_token_ms"]) == len(inputs)
    assert 0 <= stats["median_first_token_ms"] <= stats["p95_first_token_ms"]


def test_adaptive_preserves_order_and_handles_empty_submissions():
    model = PositionModel([])
    policy = AdaptiveScheduler()
    metrics = {}
    pool = PrefixPool(model, BLOCK, 1)
    assert decode_many(pool, [], 1, scheduler=policy, metrics=metrics) == []
    assert metrics["p95_first_token_ms"] is None
    inputs = [[3], [6, 2], [3, 2, 1], [4], [1, 2], [5]]
    for caps in [[7]*6, [12, 1, 10, 2, 6, 3]]:
        actual = decode_many(pool, inputs, caps, {22}, max_batch=2, scheduler=policy,
                             chunked_prefill=True, metrics=metrics)
        assert actual == [decode(model, p, n, {22}, "greedy")[0] for p, n in zip(inputs, caps)]
        assert metrics["decision"]["schedule"] == metrics["schedule"]
    assert len(policy.stops) == 12
    with pytest.raises(ValueError):
        decode_many(pool, inputs, 1, continuous=True, scheduler=policy)
    with pytest.raises(ValueError):
        decode_many(pool, inputs, 1, chunked_prefill=True)


def test_staging_early_eos_oversized_snapshot_and_eviction():
    model = PositionModel([])
    pool = PrefixPool(model, BLOCK, 1)
    inputs = [[3], [5], [6]*BLOCK+[2], [6]*BLOCK+[5], [0]*BLOCK+[2]]
    caps = [8, 7, 5, 3, 2]
    expected = [decode(model, p, n, {22}, "greedy")[0] for p, n in zip(inputs, caps)]
    assert expected[0] == [22]
    metrics = {}
    assert decode_many(pool, inputs, caps, {22}, max_batch=2, continuous=True,
                       chunked_prefill=True, metrics=metrics) == expected
    assert pool.nbytes == 0 and pool.misses == 3


def test_scheduler_uses_only_current_profile_and_resets_reused_metrics():
    policy = AdaptiveScheduler()
    pool = PrefixPool(PositionModel([]), BLOCK, 1)
    profile = [{"merge_ms": 999}]
    metrics = {}
    decode_many(pool, [[1], [2]], 2, scheduler=policy, metrics=metrics,
                refill_profile=profile)
    assert policy.refill_ms == 11
    assert metrics["decision"]["schedule"] == "fixed"
    decode_many(pool, [[1], [2]], 2, continuous=True, metrics=metrics)
    assert "decision" not in metrics and metrics["schedule"] == "continuous"


@pytest.mark.parametrize("aware", [True, False])
def test_real_replay_is_learned_after_completion_and_never_skips_guard(aware):
    from test_queue import HalfSensitive

    model = HalfSensitive()
    pool = PrefixPool(model, BLOCK, 1)
    policy = AdaptiveScheduler(replay_aware=aware)
    metrics = {}
    inputs = [[5], [4]]
    expected = [decode(model, p, 4, {6}, "greedy")[0] for p in inputs]
    for trial in range(2):
        assert decode_many(pool, inputs, 4, {6}, max_batch=2, scheduler=policy,
                           metrics=metrics) == expected
        assert metrics["fp16_checked"] and metrics["corrected_requests"] == 2
        assert metrics["decision"]["replay_sources"] == int(aware and trial > 0)
        if aware and trial:
            assert metrics["decision"]["fixed_replay_ms"] > 0
    # Disabling recovery on this synthetic example produces incorrect IDs.
    # The control above disables scheduling costs only, retaining recovery.
    assert decode_many(pool, inputs, 4, {6}, max_batch=2, guard=False,
                       scheduler=policy, metrics=metrics) != expected
    assert not metrics["fp16_checked"]
    assert metrics["decision"]["replay_sources"] == 0


def test_non_half_queues_do_not_train_replay_costs():
    policy = AdaptiveScheduler()
    pool = PrefixPool(PositionModel([]), BLOCK, 1)
    metrics = {}
    for _ in range(2):
        decode_many(pool, [[2], [3]], 4, max_batch=2, scheduler=policy, metrics=metrics)
        assert not metrics["fp16_checked"]
        assert metrics["decision"]["replay_sources"] == 0


def test_short_first_admission_restores_submission_order():
    model = PositionModel([])
    pool = PrefixPool(model, BLOCK, BLOCK*8)
    inputs = [[doc]*BLOCK+[q] for q in range(5) for doc in (1, 2, 3)]
    caps = [n for n in (4, 16, 8, 32, 12) for _ in range(3)]
    expected = [decode(model, p, n, set(), "greedy")[0] for p, n in zip(inputs, caps)]
    metrics = {}
    assert decode_many(pool, inputs, caps, max_batch=4, scheduler=AdaptiveScheduler(),
                       chunked_prefill=True, metrics=metrics) == expected
    assert metrics["decision"]["short_first_groups"] == 2


def test_prefill_forecast_tracks_residency_without_touching_pool():
    policy = AdaptiveScheduler()
    pool = PrefixPool(PositionModel([]), BLOCK, BLOCK*8)
    prompts = [[1]*BLOCK+[i] for i in range(4)]
    caps = [8, 2, 8, 2]
    cold = policy.plan(pool, prompts, caps, 2)
    assert cold["predicted_prefill_ms"] > 0
    pool.acquire(prompts[0])
    warm = policy.plan(pool, prompts, caps, 2)
    assert warm["predicted_prefill_ms"] == 0
    assert (pool.hits, pool.misses, pool.evictions) == (0, 1, 0)


@pytest.mark.parametrize("chunked", [True, False])
@pytest.mark.parametrize("eos", [{6}, {7}, set()])
def test_delayed_checks_survive_prefix_eviction_and_final_drain(chunked, eos):
    from test_queue import HalfSensitive

    model = HalfSensitive()
    pool = PrefixPool(model, BLOCK, BLOCK*8)
    prompts = [[doc]*BLOCK+[5] for doc in (1, 2, 3) for _ in range(4)]
    caps = [8, 2, 8, 2]*3
    expected = [decode(model, p, cap, eos, "greedy")[0] for p, cap in zip(prompts, caps)]
    metrics = {}
    actual = decode_many(pool, prompts, caps, eos, max_batch=2, metrics=metrics,
                         scheduler=AdaptiveScheduler(refill_ms=0), chunked_prefill=chunked)
    assert actual == expected
    assert metrics["schedule"] == "continuous"
    assert 0 < metrics["deferred_checks"] <= metrics["replayed_requests"]
    immediate = {}
    control = PrefixPool(model, BLOCK, BLOCK*8)
    policy = AdaptiveScheduler(refill_ms=0, stall_aware=False)
    assert decode_many(control, prompts, caps, eos, max_batch=2, metrics=immediate,
                       scheduler=policy, chunked_prefill=chunked) == expected
    assert immediate["replayed_requests"] == metrics["replayed_requests"]
    assert (control.misses, control.evictions) == (pool.misses, pool.evictions)
    assert metrics["corrected_requests"] > 0
    assert metrics["prefill_ms"] >= metrics["staged_ms"]
    assert pool.evictions > 0


@pytest.mark.parametrize("chunked", [False, True])
def test_wave_predictions_account_for_every_admission_and_restore_order(chunked):
    model = PositionModel([])
    pool = PrefixPool(model, BLOCK, BLOCK*16)
    inputs = [[i//3]*BLOCK+[i] for i in range(10)]
    caps = [4]*9+[48]
    metrics = {}
    actual = decode_many(pool, inputs, caps, max_batch=4, metrics=metrics,
                         scheduler=AdaptiveScheduler(), chunked_prefill=chunked)
    assert actual == [decode(model, p, n, set(), "greedy")[0] for p, n in zip(inputs, caps)]
    stalls = metrics["prefill_stalls"]
    assert [i for row in stalls for i in row["indices"]] == metrics["decision"]["document_order"]
    assert sum(row["actual_ms"] for row in stalls) + metrics["staged_ms"] == pytest.approx(metrics["prefill_ms"])
    assert sum(row["staged_tokens"] for row in stalls) == metrics["staged_tokens"]
    assert stalls[0]["kind"] == "cold"
    assert stalls[0]["predicted_ms"] == 180
    assert all(row["predicted_ms"] >= 0 for row in stalls)
    assert any(row["staged_tokens"] for row in stalls) == chunked


def test_fixed_stalls_and_explicit_control_clear_previous_trace():
    pool = PrefixPool(PositionModel([]), BLOCK, BLOCK*8)
    prompts = [[2]*BLOCK+[i] for i in range(4)]
    stats = {}
    policy = AdaptiveScheduler()
    decode_many(pool, prompts, 2, max_batch=2, metrics=stats, scheduler=policy)
    assert stats["schedule"] == "fixed"
    assert [s["predicted_ms"] for s in stats["prefill_stalls"]] == [90, 0]
    decode_many(pool, prompts, 2, metrics=stats)
    assert stats["prefill_stalls"] == []


def test_fp16_hazard_counts_real_checked_positions_only():
    from test_queue import HalfSensitive

    policy = AdaptiveScheduler()
    pool = PrefixPool(HalfSensitive(), BLOCK, 1)
    inputs = [[5], [4]]
    stats = {}
    expected = [decode(pool.model, p, 64, {7}, "greedy")[0] for p in inputs]
    for guard in (True, False):
        ids = decode_many(pool, inputs, 64, {7}, max_batch=2, scheduler=policy,
                          guard=guard, metrics=stats)
        if guard:
            assert ids == expected
            assert stats["fp16_checks"] == [[1, 1], [2, 1]]
        else:
            assert stats["fp16_checks"] == [[0, 0], [0, 0]]
        forecast = policy.plan(pool, inputs, [64, 64], 2)["long_replay"][0]
        assert forecast["checked_history"] == 3
        assert forecast["near_tie_rate"] == pytest.approx(6/131)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("eos", [set(), {5}, {6}, {7}])
def test_long_first_serial_resume_matches_uncached_after_ties_and_eos(chunked, eos):
    from test_queue import HalfSensitive

    model = HalfSensitive()
    pool = PrefixPool(model, BLOCK, BLOCK*8)
    docs = [0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    prompts = [[doc]*BLOCK + [4 if i == 0 else 1] for i, doc in enumerate(docs)]
    caps = [128, 8, 16, 8, 12, 8, 24, 16, 8, 12]
    expected = [decode(model, p, n, eos, "greedy")[0] for p, n in zip(prompts, caps)]
    stats = {}
    result = decode_many(pool, prompts, caps, eos, max_batch=4, metrics=stats,
                         scheduler=AdaptiveScheduler(), chunked_prefill=chunked)
    assert result == expected
    assert stats["decision"]["lead_request"] == 0
    assert stats["first_token_ms"][0] < min(stats["first_token_ms"][1:])
    if not eos or eos == {6}:
        assert stats["handoff_verified"] > 0
        assert stats["corrected_requests"] > 0
    if eos == {5}:
        assert stats["handoff_verified"] == 0
        assert stats["fp16_checks"][0] == [0, 0]
    assert sorted(i for wave in stats["prefill_stalls"] for i in wave["indices"]) == list(range(10))


@pytest.mark.parametrize("compact,peak", [(True, 1), (False, 4)])
def test_private_checkpoint_bound_with_replay_and_eviction(compact, peak):
    from test_queue import HalfSensitive

    model = HalfSensitive()
    pool = PrefixPool(model, BLOCK, BLOCK*8)
    prompts = [[doc]*BLOCK + [4] for doc in (0, 1, 1, 1, 2, 2, 2, 3, 3, 3)]
    caps = [128, 8, 16, 8, 12, 8, 24, 16, 8, 12]
    expected = [decode(model, prompt, cap, set(), "greedy")[0]
                for prompt, cap in zip(prompts, caps)]
    metrics = {}
    actual = decode_many(pool, prompts, caps, max_batch=4, metrics=metrics,
                         scheduler=AdaptiveScheduler(compact=compact), chunked_prefill=True)
    assert actual == expected
    assert pool.evictions > 0 and metrics["corrected_requests"] > 0
    assert metrics["decision"]["checkpoint_limit"] == metrics["peak_checkpoints"] == peak
    assert metrics["handoff_verified"] > 0
    if compact:
        assert metrics["checkpoint_hits"] == 1
    else:
        assert metrics["checkpoint_hits"] > 1
    decode_many(pool, [[3], [4]], 2, metrics=metrics)
    assert metrics["peak_checkpoints"] == metrics["checkpoint_hits"] == 0


@pytest.mark.parametrize("eos", [set(), {5}, {6}, {7}])
@pytest.mark.parametrize("chunked", [False, True])
def test_priority_wave_with_early_stops_and_guarded_replay(eos, chunked):
    from test_queue import HalfSensitive

    model = HalfSensitive()
    pool = PrefixPool(model, BLOCK, BLOCK*16)
    caps = [12, 8, 24, 8, 48, 8, 12, 32, 12, 64, 16, 8, 16, 80]
    docs = [1]*4 + [2]*2 + [3]*3 + [4]*2 + [5]*3
    inputs = [[doc]*BLOCK + [4] for doc in docs]
    expected = [decode(model, p, n, eos, "greedy")[0] for p, n in zip(inputs, caps)]
    stats = {}
    out = decode_many(pool, inputs, caps, eos, max_batch=6, scheduler=AdaptiveScheduler(),
                      chunked_prefill=chunked, metrics=stats)
    assert out == expected
    plan = stats["decision"]
    assert plan["first_wave"][:2] == [13, 9]
    assert plan["kv_reserve"] == max(caps)
    assert set(plan["first_wave"]) == set(plan["document_order"][:6])
    assert sorted(range(len(inputs)), key=stats["first_token_ms"].__getitem__)[:2] == [13, 9]
    assert stats["peak_checkpoints"] == plan["checkpoint_limit"] == 0
    assert sorted(i for s in stats["prefill_stalls"] for i in s["indices"]) == list(range(len(inputs)))
    if not eos:
        assert stats["corrected_requests"] > 0
    if eos == {5}:
        assert stats["batch_tokens"] == len(inputs)


def test_priority_wave_preserves_compact_start_for_wide_prompts():
    model = PositionModel([])
    prompts = [[doc]*BLOCK + [1]*(BLOCK if j == 1 else 0) + [j]
               for doc, count in enumerate([3, 4, 2, 3]) for j in range(count)]
    caps = [8, 8, 24, 32, 16, 8, 12, 16, 48, 64, 8, 8]
    expected = [decode(model, p, n, set(), "greedy")[0] for p, n in zip(prompts, caps)]
    for enabled in (True, False):
        pool = PrefixPool(model, BLOCK, BLOCK*16)
        stats = {}
        out = decode_many(pool, prompts, caps, max_batch=4, metrics=stats, chunked_prefill=True,
                          scheduler=AdaptiveScheduler(early_wave=enabled))
        assert out == expected
        plan = stats["decision"]
        assert plan["wide_start"] and plan["lead_request"] is None
        assert stats["peak_checkpoints"] == 0
        assert plan["first_wave"] is None
        assert plan["kv_reserve"] == (max(caps) if enabled else None)
        assert stats["first_token_ms"][9] == stats["first_token_ms"][10]


@pytest.mark.parametrize("late_tie", [False, True])
def test_long_survivor_keeps_guard_after_skipping_clean_handoff(late_tie):
    import mlx.core as mx

    class TailModel(PositionModel):
        def __call__(self, x, cache):
            logits = super().__call__(x, cache).astype(mx.float16)
            if late_tie and x.shape == (1, 1) and cache[0].size() == 715 + 80:
                return logits * .01
            return logits

    model = TailModel([])
    inputs = [[doc]*715 + [1] for doc in [1, 1, 2, 2, 2, 3, 3, 4, 4]]
    caps = [7, 20, 12, 96, 6, 16, 9, 32, 8]
    reference = [decode(model, p, n, set(), "greedy")[0] for p, n in zip(inputs, caps)]
    stats = {}
    result = decode_many(PrefixPool(model, BLOCK, 1), inputs, caps, max_batch=3,
                         scheduler=AdaptiveScheduler(), chunked_prefill=True, metrics=stats)
    assert result == reference
    assert stats["decision"]["handoff_steps"]
    assert stats["handoff_verified"] == 0
    assert stats["fp16_checks"][3] == [95, int(late_tie)]
    assert stats["checkpoint_hits"] == int(late_tie)
    assert stats["replayed_tokens"] == (79 if late_tie else 0)


def test_first_wave_finishes_prefix_users_before_eviction():
    model = PositionModel([])
    inputs = [[doc]*BLOCK + [i] for i, doc in enumerate([1, 1, 2, 2, 3, 3, 4, 4, 5, 5])]
    caps = [64, 8, 10, 20, 72, 6, 68, 18, 10, 8]
    expected = [decode(model, p, n, set(), "greedy")[0] for p, n in zip(inputs, caps)]
    pool = PrefixPool(model, BLOCK, BLOCK*8*2)
    metrics = {}
    out = decode_many(pool, inputs, caps, max_batch=5, metrics=metrics,
                      scheduler=AdaptiveScheduler(), chunked_prefill=True)
    assert out == expected
    wave = metrics["decision"]["first_wave"]
    assert wave[:2] == [4, 6]
    assert wave[2:] == [5, 7, 0]
    assert sorted(wave) == sorted(metrics["decision"]["document_order"][:5])
