"""Host-only checks. These run without importing MLX or loading weights."""
import pytest

from fluxinfer.batched import batches, decode_many, token_limits
from fluxinfer.prefix import BLOCK, PrefixPool


def test_one_prefix_lookup_per_request(monkeypatch):
    pool = PrefixPool(None, BLOCK, 1)
    a, b = [1]*BLOCK, [2]*BLOCK
    prompts = [a+[4], b+[1], a+[2, 3], [1], a+[3], [2, 5], b+[2], a+[1]]
    original = pool.key
    calls = []
    monkeypatch.setattr(pool, "key", lambda p: calls.append(p) or original(p))
    assert list(batches(pool, prompts, 2)) == [[0, 4], [7], [2], [1, 6], [3], [5]]
    assert calls == prompts
    calls.clear()
    assert list(batches(pool, prompts, 3, pad=True)) == [[0, 2, 4], [7], [1, 6], [3, 5]]
    assert calls == prompts


def test_longer_caps_first_preserves_prefix_priority_and_tie_order():
    pool = PrefixPool(None, BLOCK, 1)
    a, b = [1]*BLOCK, [2]*BLOCK
    prompts = [a+[1], b+[2], a+[3], a+[4], b+[5], [1], [2]]
    limits = [1, 6, 2, 2, 7, 10, 4]
    assert list(pool.order(prompts, limits=limits)) == [2, 3, 0, 4, 1, 5, 6]
    assert list(pool.order(prompts)) == [0, 2, 3, 1, 4, 5, 6]
    assert limits == [1, 6, 2, 2, 7, 10, 4]


@pytest.mark.parametrize("continuous", [True, False])
def test_validate_before_acquiring_or_loading_any_model(continuous):
    pool = PrefixPool(None, BLOCK, 1)
    assert decode_many(pool, [], 1, continuous=continuous) == []
    assert token_limits(4, 3) == [4, 4, 4]
    assert token_limits((1, 2), 2) == [1, 2]
    for caps in ([3], [0, 1], [2, -1], [2, 1.5], [2, True], [1, 2, 3], 0, 1.5):
        with pytest.raises(ValueError):
            decode_many(pool, [[1], [2]], caps, continuous=continuous)
    for prompts, width in [([[1], []], 2), ([[1]], 0), ([[1]], 1.5)]:
        with pytest.raises(ValueError):
            decode_many(pool, prompts, 2, max_batch=width, continuous=continuous)


def _measurement(schedule, tokens, ms):
    return dict(fp16_checked=True, schedule=schedule, batch_tokens=tokens,
                replay_seconds=ms / 1000)


def test_replay_estimate_is_neutral_until_both_schedules_are_measured():
    from fluxinfer.scheduling import AdaptiveScheduler

    pool = PrefixPool(None, BLOCK, 1)
    inputs = [[1], [2], [3], [4]]
    caps = [10, 2, 10, 2]
    policy = AdaptiveScheduler(step_ms=1)
    cold = policy.plan(pool, inputs, caps, 2)
    assert cold["replay_sources"] == 0 and cold["predicted_savings_ms"] == 8
    policy.record_replay(inputs, caps, 2, _measurement("continuous", 24, 12))
    single = policy.plan(pool, inputs, caps, 2)
    assert single["fixed_replay_ms"] == single["continuous_replay_ms"] == 12
    assert single["schedule"] == "continuous"
    policy.record_replay(inputs, caps, 2, _measurement("fixed", 24, 0))
    paired = policy.plan(pool, inputs, caps, 2)
    assert paired["replay_sources"] == 2 and paired["schedule"] == "fixed"
    assert paired["predicted_savings_ms"] == -4
    assert policy.plan(pool, inputs, caps, 2, guard=False) == cold
    # A new zero-cost observation counts toward the weighted rate.
    policy.record_replay(inputs, caps, 2, _measurement("continuous", 12, 0))
    tie = policy.plan(pool, inputs, caps, 2)
    assert tie["continuous_replay_ms"] == 8 and tie["schedule"] == "fixed"


def test_replay_scaling_history_bound_and_workload_isolation():
    from fluxinfer.scheduling import AdaptiveScheduler

    pool = PrefixPool(None, BLOCK, 1)
    inputs, caps = [[1], [2]], [8, 8]
    policy = AdaptiveScheduler()
    policy.record_replay(inputs, caps, 2, _measurement("fixed", 16, 16))
    policy.observe([[1, 2], [1]*8], caps, 0, 0)
    plan = policy.plan(pool, inputs*2, caps*2, 2)
    assert plan["expected_tokens"] == plan["fixed_replay_ms"] == 20
    assert policy.plan(pool, inputs, caps, 3)["replay_sources"] == 0
    assert policy.plan(pool, inputs, [32, 32], 2)["replay_sources"] == 0
    assert policy.plan(pool, [[1]*512]*2, caps, 2)["replay_sources"] == 0
    for _ in range(64):
        policy.record_replay(inputs, caps, 2, _measurement("continuous", 16, 1))
    assert policy.plan(pool, inputs, caps, 2)["replay_sources"] == 1
    assert policy.plan(pool, inputs, caps, 2)["fixed_replay_ms"] == pytest.approx(10/16)


def test_changed_padding_uses_common_estimate_without_carrying_schedule_bias():
    from fluxinfer.scheduling import AdaptiveScheduler

    policy = AdaptiveScheduler(step_ms=1)
    pool = PrefixPool(None, BLOCK, 1)
    caps = [10, 2, 10, 2]
    inputs = [[1, 2], [3], [4], [5, 6]]
    policy.record_replay(inputs, caps, 2, _measurement("fixed", 24, 0))
    policy.record_replay(inputs, caps, 2, _measurement("continuous", 24, 32))
    assert policy.plan(pool, inputs, caps, 2)["schedule"] == "fixed"
    shifted = policy.plan(pool, inputs[1:]+inputs[:1], caps, 2)
    assert shifted["fixed_replay_ms"] == shifted["continuous_replay_ms"] == 16
    assert shifted["schedule"] == "continuous" and shifted["replay_sources"] == 0


def test_sparse_and_noisy_replay_evidence_has_less_influence():
    from fluxinfer.scheduling import AdaptiveScheduler

    pool = PrefixPool(None, BLOCK, 1)
    inputs, caps = [[1], [2], [3], [4]], [10, 2, 10, 2]

    def forecast(costs, aware=True):
        policy = AdaptiveScheduler(step_ms=1, latency_aware=aware)
        for cost in costs:
            for mode, ms, delay in [("fixed", 0, 15), ("continuous", cost, 5)]:
                sample = _measurement(mode, 24, ms)
                sample.update(median_first_token_ms=delay, p95_first_token_ms=delay+5)
                policy.record_replay(inputs, caps, 2, sample)
        return policy.plan(pool, inputs, caps, 2)

    sparse = forecast([12])
    assert sparse["paired_samples"] == 1 and sparse["replay_weight"] == .5
    assert sparse["predicted_savings_ms"] == -4
    assert sparse["decision_score_ms"] == 3  # latency bonus capped at 1 ms
    assert sparse["schedule"] == "continuous"
    assert forecast([12], False)["schedule"] == "fixed"
    stable = forecast([12]*8)
    noisy = forecast([0, 24]*4)
    assert stable["schedule"] == "fixed" and noisy["schedule"] == "continuous"
    assert noisy["replay_weight"] < stable["replay_weight"]


def test_early_admission_reduces_wait_without_extending_decode():
    from fluxinfer.scheduling import AdaptiveScheduler

    pool = PrefixPool(None, BLOCK, 1)
    inputs = [[doc]*BLOCK+[q] for q in range(12) for doc in range(4)]
    caps = [n for n in (16, 32, 64, 128)*3 for _ in range(4)]
    old = AdaptiveScheduler(latency_aware=False).plan(pool, inputs, caps, 6)
    new = AdaptiveScheduler().plan(pool, inputs, caps, 6)
    assert new["short_first_groups"] == 3
    assert new["continuous_steps"] == old["continuous_steps"] == 480
    assert new["continuous_median_wait_steps"] < old["continuous_median_wait_steps"]


def test_tail_wave_includes_all_simultaneous_prefills():
    from fluxinfer.scheduling import AdaptiveScheduler

    policy = AdaptiveScheduler(step_ms=10, refill_ms=0)
    pool = PrefixPool(None, BLOCK, 1)
    inputs = [[i//10]*BLOCK+[1] for i in range(20)]
    caps = [4, 1, 1, 8, 1, 2, 4, 8, 8, 1, 4, 8, 1, 4, 8, 2, 2, 4, 2, 1]
    initial = policy.plan(pool, inputs, caps, 2)
    assert initial["short_first_groups"] == 1
    # Rows 19 and 20 enter together with early short jobs. Longest-first
    # separates them, keeping the last row's private prefill outside p95.
    inputs[-1] += [1]*BLOCK
    changed = policy.plan(pool, inputs, caps, 2)
    assert changed["short_first_groups"] == 0
    assert changed["predicted_prefill_ms"] == initial["predicted_prefill_ms"] * 1.5
    assert changed["continuous_p95_admission_ms"] < initial["continuous_p95_admission_ms"]


def test_prefill_calibration_is_bounded_and_skips_empty_work():
    from fluxinfer.scheduling import AdaptiveScheduler

    policy = AdaptiveScheduler()
    initial = policy.prefill_unit_ms
    policy.observe_prefill(0, 500)
    assert policy.prefill_unit_ms == initial
    policy.observe_prefill(20, 40)
    assert policy.prefill_unit_ms == 1.5 * initial
    policy.observe_prefill(20, 100000)
    assert policy.prefill_unit_ms == 2.5 * 1.5 * initial


def test_stall_forecast_charges_shared_work_once_and_removes_staged_chunks():
    from fluxinfer.scheduling import AdaptiveScheduler

    pool = PrefixPool(None, 2*BLOCK, 1)
    policy = AdaptiveScheduler()
    prompts = [[1]*(2*BLOCK)+[2]*65, [1]*(2*BLOCK)+[3]]
    cold = policy.forecast_stall(pool, prompts)
    assert cold["predicted_ms"] == 200
    partial = policy.forecast_stall(pool, prompts, staged_prefix=BLOCK)
    assert partial["predicted_ms"] == 110
    policy.observe_stall(partial, 220)
    assert policy.forecast_stall(pool, prompts)["predicted_ms"] == 250
    # Cold-wave observations should not increase the private rate.
    assert policy.forecast_stall(pool, [[1]*65])["predicted_ms"] == 20
    assert policy.forecast_stall(pool, [[1]*65], staged_private=64)["predicted_ms"] == 0
    assert pool.misses == pool.hits == 0


def test_long_document_moves_forward_only_if_extra_blocking_work_is_small():
    from fluxinfer.scheduling import AdaptiveScheduler

    pool = PrefixPool(None, BLOCK, 1)
    inputs = [[i//3]*BLOCK+[1] for i in range(10)]
    caps = [4]*9+[48]
    scheduler = AdaptiveScheduler()
    plan = scheduler.plan(pool, inputs, caps, 4, chunked=True)
    assert plan["document_order"] == [9] + list(range(9))
    assert plan["continuous_steps"] == 48
    assert plan["continuous_peak_prefill_ms"] == 180
    inputs[9] += [1]*BLOCK
    assert scheduler.plan(pool, inputs, caps, 4, chunked=True)["document_order"] is None


def test_risk_prices_only_long_rows_that_start_with_peers():
    from fluxinfer.scheduling import AdaptiveScheduler, _exposed_rows

    # A surviving row still has a batched history. A new final singleton does not.
    assert _exposed_rows([0, 1, 2], [2, 2, 96], 2) == {0, 1}
    assert _exposed_rows([0, 1, 2], [2, 3, 96], 2) == {0, 1, 2}
    pool = PrefixPool(None, BLOCK, 1)
    prompts = [[i]*755 for i in (0, 1, 1, 1, 2, 2, 2, 3, 3, 3)]
    caps = [96, 8, 16, 8, 12, 8, 24, 16, 8, 12]
    policy = AdaptiveScheduler(long_first=False)
    previous = AdaptiveScheduler(request_aware=False)
    plan = policy.plan(pool, prompts, caps, 4, chunked=True)
    assert plan["schedule"] == "continuous"
    raw = AdaptiveScheduler(risk_margin=0, long_first=False).plan(pool, prompts, caps, 4, chunked=True)
    assert raw["schedule"] == "fixed"
    assert previous.plan(pool, prompts, caps, 4, chunked=True)["schedule"] == "continuous"
    assert policy.plan(pool, prompts, caps, 4, guard=False)["long_replay"] == []
    risk, = plan["long_replay"]
    assert risk["fixed_ms"] == 0
    assert risk["continuous_ms"] > plan["extra_replay_ms"] > 0
    assert risk["priced_delta_ms"] == plan["extra_replay_ms"]
    longer = [128] + caps[1:]
    assert policy.plan(pool, prompts, longer, 4, chunked=True)["schedule"] == "fixed"
    assert risk["probability_if_batched"] == pytest.approx(1 - (31/32)**96)
    expected = sum(i/32*(31/32)**(96-i) for i in range(1, 97))
    assert risk["expected_checked_prefix"] == pytest.approx(expected)
    policy.observe([[1]*96], [96], 0, 0, checks=[[96, 0]])
    revised = policy.plan(pool, prompts, caps, 4, chunked=True)
    assert revised["long_replay"][0]["checked_history"] == 96
    assert revised["extra_replay_ms"] < plan["extra_replay_ms"]
    assert revised["schedule"] == "continuous"


def test_empirical_pair_replaces_long_replay_prior():
    from fluxinfer.scheduling import AdaptiveScheduler

    pool = PrefixPool(None, BLOCK, 1)
    inputs = [[1]*600, [2]*600]
    caps = [96, 12]
    policy = AdaptiveScheduler()
    assert policy.plan(pool, inputs, caps, 2)["extra_replay_ms"] > 0
    for schedule in ("fixed", "continuous"):
        policy.record_replay(inputs, caps, 2, _measurement(schedule, 108, 10))
    plan = policy.plan(pool, inputs, caps, 2)
    assert plan["replay_sources"] == 2 and plan["extra_replay_ms"] == 0
    assert plan["schedule"] == "continuous"


def test_chat_prior_yields_to_censored_history_and_requires_eos():
    from fluxinfer.scheduling import AdaptiveScheduler

    prompts = [[n]*20 for n in range(12)]
    caps = [32]*12
    pool = PrefixPool(None, BLOCK, 1)
    policy = AdaptiveScheduler()
    cold = policy.plan(pool, prompts, caps, 4)
    assert cold["chat_stop_source"] == "prior"
    assert cold["schedule"] == "continuous"
    assert 0 < cold["expected_early_stops"] < 12
    assert policy.plan(pool, prompts, caps, 4, eos_enabled=False)["expected_early_stops"] == 0
    policy.observe([[1]*32]*12, caps, 0, 0, prompts=prompts)
    learned = policy.plan(pool, prompts, caps, 4)
    assert learned["chat_stop_source"] == "history"
    assert learned["schedule"] == "fixed" and learned["expected_early_stops"] == 0
    policy.observe([[1]*4]*12, caps, 0, 0, prompts=prompts)
    assert policy.plan(pool, [[1]*600]*12, caps, 4)["expected_tokens"] == 384


def test_long_risk_rises_after_checked_ties_and_expires():
    from fluxinfer.scheduling import AdaptiveScheduler

    pool = PrefixPool(None, BLOCK, 1)
    prompts = [[i]*755 for i in (0, 1, 1, 1, 2, 2, 2, 3, 3, 3)]
    caps = [96, 8, 16, 8, 12, 8, 24, 16, 8, 12]
    policy = AdaptiveScheduler(long_first=False)
    policy.observe([[1]*96], [96], 0, 0, checks=[[96, 12]])
    hot = policy.plan(pool, prompts, caps, 4, chunked=True)
    assert hot["schedule"] == "fixed"
    assert hot["long_replay"][0]["near_tie_rate"] > 1/32
    policy.observe([[1]*96]*128, [96]*128, 0, 0, checks=[[96, 0]]*128)
    cooled = policy.plan(pool, prompts, caps, 4, chunked=True)
    assert cooled["schedule"] == "continuous"
    assert cooled["long_replay"][0]["checked_history"] == 128*96
    for value in (-1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            AdaptiveScheduler(risk_margin=value)


def test_long_first_bounds_replay_at_the_end_of_shared_decoding():
    from fluxinfer.scheduling import AdaptiveScheduler

    pool = PrefixPool(None, BLOCK, 1)
    prompts = [[i]*755 for i in (1, 1, 1, 2, 2, 2, 3, 3, 3, 0)]
    caps = [8, 16, 8, 12, 8, 24, 16, 8, 12, 128]
    old = AdaptiveScheduler(long_first=False).plan(pool, prompts, caps, 4, chunked=True)
    plan = AdaptiveScheduler().plan(pool, prompts, caps, 4, chunked=True)
    assert old["schedule"] == "fixed"
    assert plan["schedule"] == "continuous"
    assert plan["lead_request"] == 9
    assert plan["handoff_steps"] == 40
    assert plan["extra_replay_ms"] == 360
    assert plan["extra_replay_ms"] < old["extra_replay_ms"]


@pytest.mark.parametrize("spread", [BLOCK-1, BLOCK, BLOCK+1])
def test_compact_avoids_an_extra_offset_for_wide_private_suffixes(spread):
    from fluxinfer.scheduling import AdaptiveScheduler

    pool = PrefixPool(None, BLOCK, 1)
    prompts = [[doc]*(BLOCK+1+spread*(j == 1))
               for doc, count in enumerate([3, 4, 2, 3]) for j in range(count)]
    caps = [8, 8, 24, 32, 16, 8, 12, 16, 48, 64, 8, 8]
    old = AdaptiveScheduler(compact=False).plan(pool, prompts, caps, 4, chunked=True)
    plan = AdaptiveScheduler().plan(pool, prompts, caps, 4, chunked=True)
    assert old["schedule"] == plan["schedule"] == "continuous"
    assert plan["document_order"] == old["document_order"]
    assert plan["handoff_steps"] is None
    assert plan["wide_start"] == (spread >= BLOCK)
    assert plan["lead_request"] == (None if spread >= BLOCK else 9)
    assert old["lead_request"] == 9 and old["checkpoint_limit"] == 4
    assert plan["checkpoint_limit"] == 0


@pytest.mark.parametrize("extra", [BLOCK-1, BLOCK, BLOCK+1])
def test_multiple_long_rows_only_start_early_below_padding_boundary(extra):
    from fluxinfer.scheduling import AdaptiveScheduler

    pool = PrefixPool(None, BLOCK, 1)
    caps = [12, 8, 24, 8, 48, 8, 12, 32, 12, 64, 16, 8, 16, 80]
    docs = [1]*4 + [2]*2 + [3]*3 + [4]*2 + [5]*3
    prompts = [[doc]*BLOCK+[4] for doc in docs]
    prompts[13] += [3]*extra
    plan = AdaptiveScheduler().plan(pool, prompts, caps, 6, chunked=True)
    assert plan["document_order"][:6] == [13, 12, 11, 9, 10, 4]
    assert plan["first_wave"] == ([13, 9, 12, 11, 10, 4] if extra < BLOCK else None)
    assert plan["checkpoint_limit"] == 0


def test_promote_stranded_long_row_without_extending_decode():
    from fluxinfer.scheduling import AdaptiveScheduler

    pool = PrefixPool(None, BLOCK, 1)
    inputs = [[doc]*750 for doc in [1, 2, 2, 2, 3, 3, 3, 4, 4]]
    caps = [88, 10, 14, 32, 64, 8, 18, 8, 10]
    old = AdaptiveScheduler(early_wave=False).plan(pool, inputs, caps, 4, chunked=True)
    new = AdaptiveScheduler().plan(pool, inputs, caps, 4, chunked=True)
    assert new["first_wave"][:2] == [0, 4]
    assert sorted(new["document_order"]) == list(range(len(inputs)))
    assert new["continuous_steps"] <= old["continuous_steps"]
    assert new["predicted_prefill_ms"] == old["predicted_prefill_ms"]
