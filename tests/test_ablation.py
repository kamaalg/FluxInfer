"""Controls for measuring schedule selection independently of live replay."""
import pytest

from examples.bench_ablation import effects, modes
from fluxinfer.batched import decode_many
from fluxinfer.engine import decode
from fluxinfer.prefix import PrefixPool, BLOCK
from test_queue import HalfSensitive


def test_effects_use_common_denominator_and_keep_interaction():
    data = dict(previous=10, previous_live=9, schedule_only=8, adaptive=6)
    e = effects(data, "previous", "previous_live")
    assert e["scheduling_only_pp"] == 20
    assert e["replay_only_pp"] == 10
    assert e["replay_after_scheduling_pp"] == 20
    assert e["scheduling_after_replay_pp"] == 30
    assert e["interaction_pp"] == 10
    assert e["combined_pct"] == 40
    assert e["scheduling_only_pp"] + e["replay_only_pp"] + e["interaction_pp"] == e["combined_pct"]


@pytest.mark.parametrize("off,on", [("continuous", "continuous_live"), ("chunked", "chunked_live"),
                                    ("previous", "previous_live"), ("schedule_only", "adaptive")])
def test_replay_toggle_keeps_admissions_and_guard(off, on):
    model = HalfSensitive()
    prompts = [[i//2]*609 + [5] for i in range(6)]
    caps = [16, 20, 8, 12, 96, 8]
    reference = [decode(model, p, cap, set(), "greedy")[0] for p, cap in zip(prompts, caps)]
    records = []
    for name in (off, on):
        stats = {}
        out = decode_many(PrefixPool(model, BLOCK, 1), prompts, caps, max_batch=3,
                          metrics=stats, pad=True, **modes()[name])
        assert out == reference
        records.append(stats)
    before, after = records
    assert before.get("decision") == after.get("decision")
    assert before["fp16_checks"] == after["fp16_checks"]
    assert before["live_replays"] == 0 < after["live_replays"]
    assert before["corrected_requests"] == after["corrected_requests"] > 0


def test_explicit_live_replay_does_not_require_metrics():
    model = HalfSensitive()
    prompts = [[5], [4, 5]]
    actual = decode_many(PrefixPool(model, BLOCK, 1), prompts, 3,
                         continuous=True, live_replay=True)
    assert actual == [decode(model, p, 3, set(), "greedy")[0] for p in prompts]
