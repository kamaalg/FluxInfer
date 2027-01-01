import pytest

from examples.bench_selector import cases, evaluate
from fluxinfer.batched import decode_many
from fluxinfer.engine import decode
from fluxinfer.prefix import BLOCK, PrefixPool
from fluxinfer.scheduling import AdaptiveScheduler
from test_holdout import Tokenizer
from test_queue import HalfSensitive


def test_selector_suite_is_deterministic_and_distinct():
    rows = list(cases(Tokenizer(), 310719))
    assert rows == list(cases(Tokenizer(), 310719))
    assert len({row[0] for row in rows}) == 8
    assert sum(cap >= 64 for *_, caps in rows for cap in caps) == 8
    for _, _, width, inputs, caps in rows:
        assert len(inputs) == len(caps) > width
        assert len(set(map(tuple, inputs))) == len(inputs)


@pytest.mark.parametrize("caps,chunked,selected", [
    ([8]*6, True, "fixed"),
    ([70, 8, 8, 8, 8, 8], False, "continuous"),
    ([70, 8, 8, 8, 8, 8], True, "chunked"),
    ([16, 20, 8, 12, 96, 8], True, "adaptive"),
])
@pytest.mark.parametrize("eos", [set(), {6}])
def test_selector_branches_preserve_serial_ids(caps, chunked, selected, eos):
    model = HalfSensitive()
    pool = PrefixPool(model, BLOCK, 1)
    docs = [1]*6 if selected == "fixed" else [1, 1, 2, 2, 3, 3]
    prompts = [[doc]*609 + [5] for doc in docs]
    expected = [decode(model, p, n, eos, "greedy")[0] for p, n in zip(prompts, caps)]
    metrics = {}
    actual = decode_many(pool, prompts, caps, eos, max_batch=3, chunked_prefill=chunked,
                         scheduler=AdaptiveScheduler(predict_static=True), metrics=metrics)
    assert actual == expected
    plan = metrics["decision"]
    assert plan["selected_policy"] == selected
    assert plan["predicts_win"] == (selected == "adaptive")
    assert ("chunked" in plan["static_estimates_ms"]) == chunked
    if selected != "adaptive":
        assert plan["document_order"] is plan["first_wave"] is plan["lead_request"] is None
        assert metrics["peak_checkpoints"] == 0
        assert not metrics["deferred_checks"]
    if not chunked:
        assert metrics["staged_chunks"] == 0


def test_latency_override_is_not_counted_as_speed_prediction():
    prompts = [[i//2]*1000 for i in range(6)]
    caps = [70, 8, 8, 8, 8, 8]
    pool = PrefixPool(None, BLOCK, 1)
    plan = AdaptiveScheduler(predict_static=True).plan(pool, prompts, caps, 3, chunked=True)
    assert plan["latency_override"] and not plan["predicts_win"]
    assert plan["selected_policy"] == "adaptive"
    assert plan["static_long_wait_ms"] > 420
    assert pool.hits == pool.misses == 0


def test_score_compares_previous_policy_even_when_static_selected():
    times = dict(fixed=2, continuous=1, chunked=1.05, compact=1.2, previous=.9, adaptive=1.01)
    samples = {key: [dict(seconds=t, first_token_ms=[200], p95_first_token_ms=200, peak_bytes=1)]
               for key, t in times.items()}
    samples["adaptive"][0]["decision"] = dict(selected_policy="continuous", predicts_win=False,
                                               latency_override=False)
    row = dict(name="fallback", serial_match=True, median_seconds=times, samples=samples,
               output_lengths=[10], caps=[64])
    result = evaluate(dict(results=[row], repeats=1))
    assert result["correct_predictions"] == 0
    assert result["predictions"][0]["observed"]
    assert result["predictions"][0]["selected_gain_ms"] < 0


def test_live_replay_uses_original_padded_positions_through_refills():
    import mlx.core as mx
    from test_pool import PositionModel

    class ClosePositions(PositionModel):
        def __call__(self, x, cache):
            # Carry real position-dependent KV. Batched predictions diverge
            # and every decision is close enough to trigger verification.
            logits = super().__call__(x, cache)
            if x.shape[0] > 1:
                logits = mx.roll(logits, 1, axis=-1)
            return (logits * .01).astype(mx.float16)

    model = ClosePositions([])
    pool = PrefixPool(model, BLOCK, 1)
    prompts = [[i//2]*(BLOCK + 7*i) + [i] for i in range(8)]
    caps = [6, 8, 12, 18, 64, 8, 16, 9]
    expected = [decode(model, p, n, set(), "greedy")[0] for p, n in zip(prompts, caps)]
    metrics = {}
    out = decode_many(pool, prompts, caps, max_batch=3, metrics=metrics,
                      scheduler=AdaptiveScheduler(predict_static=True), chunked_prefill=True)
    assert out == expected
    assert metrics["refills"] > 1 and metrics["live_replays"] > 1
    assert metrics["live_prompt_tokens"] >= BLOCK*metrics["live_replays"]
    assert metrics["corrected_requests"] > 0
    assert pool.misses == len(prompts)
