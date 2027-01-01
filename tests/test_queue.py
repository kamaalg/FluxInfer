"""Benchmark failure handling must never report a failed backend as a speedup."""
import json
import sys

import pytest

from fluxinfer import queue


def test_mismatch_locations_include_length_changes():
    assert queue.mismatches([[3], [3, 4], [3, 7], [0]], [[3, 2], [3], [3, 5], [0]]) == [
        dict(request=0, token=1, actual=None, expected=2),
        dict(request=1, token=1, actual=4, expected=None),
        dict(request=2, token=1, actual=7, expected=5),
    ]


@pytest.mark.parametrize("diagnose", [False, True])
def test_cli_never_reports_divergent_timings(monkeypatch, capsys, diagnose):
    class Model:
        eos_token_ids = {99}

        def set_dtype(self, dtype):
            pass

        def parameters(self):
            return [queue.mx.array(0)]

    model = Model()
    monkeypatch.setattr(queue.mx, "device_info", lambda: {"device_name": "fixture"}, raising=False)
    monkeypatch.setattr(queue, "load", lambda _: (model, model))
    monkeypatch.setattr(queue, "prompts", lambda *args: ([], [[0], [1]]))
    monkeypatch.setattr(queue, "native", lambda *args: [3, 4])
    counts = {}

    def run(model, inputs, limits, eos, pool, mode, max_batch, pad):
        counts[mode] = counts.get(mode, 0) + 1
        # Simulate a mismatch on the second timed trial, after a valid first trial.
        fail = mode == "native_continuous" and counts[mode] == 3
        return [[3, 4], [3, 5 if fail else 4]], {"seconds": 1.0}

    monkeypatch.setattr(queue, "run", run)
    argv = ["fluxinfer.queue", "--model", "fixture", "--continuous", "--documents", "1",
            "--queries", "2", "--max-batch", "2", "--repeats", "3"]
    if diagnose:
        argv.append("--diagnose")
    monkeypatch.setattr(sys, "argv", argv)
    if not diagnose:
        with pytest.raises(RuntimeError, match="native_continuous, request 1, token 1"):
            queue.main()
        assert not capsys.readouterr().out
        return

    with pytest.raises(SystemExit) as exit_info:
        queue.main()
    assert exit_info.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["greedy_match"]
    assert report["failures"] == {
        "native_continuous": dict(trial=2, differences=[
            dict(request=1, token=1, actual=5, expected=4)
        ])
    }
    assert set(report["samples"]) == {"flux_batch", "native_batch", "flux_continuous"}
    assert all(len(trials) == 3 for trials in report["samples"].values())
    assert counts["native_continuous"] == 3


class ShapeSensitive:
    """Produce a near tie on input 5 in multi-row decode, even after refills."""

    def make_cache(self):
        from mlx_lm.models.cache import KVCache
        return [KVCache()]

    def __call__(self, x, cache):
        mx = queue.mx
        values = x[:, None, :, None].astype(mx.float32)
        cache[0].update_and_fetch(values, values)
        logits = mx.eye(16)[(x + 1) % 16]
        if x.shape[0] > 1:
            logits = logits + (x == 5)[:, :, None] * (1.015625 * mx.eye(16)[7])
        return logits


@pytest.mark.parametrize("mode", ["native_batch", "native_continuous", "flux_batch", "flux_continuous"])
def test_score_replay_follows_ids_and_positions(mode):
    model = ShapeSensitive()
    inputs = [[1], [0, 4], [0, 1], [2], [4], [2, 3, 4]]
    limits = [8, 3, 4, 3, 3, 2]
    eos = {3}
    expected = [queue.native(model, p, None, cap, eos) for p, cap in zip(inputs, limits)]
    pool = queue.PrefixPool(model, queue.BLOCK, 1)
    output, _ = queue.run(model, inputs, limits, eos, pool, mode, 3, pad=True)
    differences = queue.mismatches(output, expected)
    assert any(d["token"] == 1 and d["request"] in (4, 5) for d in differences)
    queue.inspect_scores(model, inputs, limits, eos, expected, mode, differences,
                         queue.PrefixPool(model, queue.BLOCK, 1), 3)
    for diff in differences:
        assert diff["reproduced"]
        assert diff["serial_scores"]["selected"] == 6
        row = diff["batch_scores"]
        assert (row["selected"], row["runner_up"]) == (7, 6)
        assert row["margin"] == pytest.approx(0.015625, abs=1e-5)
        assert row["kind"] == ("logits" if mode.startswith("flux") else "logprobs")


def test_no_scores_for_length_or_unreproduced_differences():
    model = ShapeSensitive()
    differences = [dict(request=0, token=0, actual=8, expected=6),
                   dict(request=1, token=1, actual=None, expected=4)]
    queue.inspect_scores(model, [[5], [2]], [2, 2], (), [[6, 7], [3, 4]],
                         "flux_batch", differences, queue.PrefixPool(model, queue.BLOCK, 1), 2)
    assert not differences[0]["reproduced"]
    assert all("batch_scores" not in diff for diff in differences)


class HalfSensitive(ShapeSensitive):
    def __call__(self, x, cache):
        return super().__call__(x, cache).astype(queue.mx.float16)


@pytest.mark.parametrize("continuous", [False, True])
@pytest.mark.parametrize("eos", [{6}, {7}, set()])
def test_fp16_guard_recovers_eos_and_regenerates_suffix(continuous, eos):
    model = HalfSensitive()
    inputs = [[5], [1, 0], [4], [1, 1, 5], [3], [0, 2]]
    limits = [6, 4, 4, 2, 3, 3]
    expected = [queue.native(model, p, None, n, eos) for p, n in zip(inputs, limits)]
    pool = queue.PrefixPool(model, queue.BLOCK, 1)
    settings = dict(max_batch=3, continuous=continuous, pad=True)
    raw = queue.decode_many(pool, inputs, limits, eos, guard=False, **settings)
    assert raw[0][0] == 7 and expected[0][0] == 6
    metrics = {}
    result = queue.decode_many(pool, inputs, limits, eos, metrics=metrics, **settings)
    assert result == expected
    assert metrics["batch_tokens"] == sum(map(len, raw))
    assert metrics["idle_slots"] == 3 * metrics["decode_steps"] - sum(map(len, raw))
    assert metrics["corrected_requests"] == sum(a != b for a, b in zip(raw, expected))
    assert metrics["replayed_requests"] == metrics["corrected_requests"]
    assert metrics["replayed_tokens"] == sum(len(b) for a, b in zip(raw, expected) if a != b)


def test_fp16_guard_stops_at_last_close_decision_and_ignores_finished_rows():
    class Tie(ShapeSensitive):
        def __call__(self, x, cache):
            mx = queue.mx
            logits = super().__call__(x, cache)
            if x.shape[0] > 1:
                logits = logits - (x == 5)[:, :, None] * (0.015625 * mx.eye(16)[7])
            return logits.astype(mx.float16)

    metrics = {}
    pool = queue.PrefixPool(Tie(), queue.BLOCK, 1)
    actual = queue.decode_many(pool, [[4], [4]], [1, 5], metrics=metrics)
    assert actual == [[5], [5, 6, 7, 8, 9]]
    assert metrics["replayed_requests"] == 1
    assert metrics["replayed_tokens"] == 2
    assert metrics["corrected_requests"] == 0


def test_continuous_replay_precedes_prefix_eviction():
    pool = queue.PrefixPool(HalfSensitive(), queue.BLOCK, queue.BLOCK * 8)
    inputs = [[doc] * queue.BLOCK + [5] for doc in (1, 2, 1, 2)]
    metrics = {}
    assert queue.decode_many(pool, inputs, 1, continuous=True, max_batch=2,
                             metrics=metrics) == [[6]] * 4
    assert metrics["corrected_requests"] == 4
    assert (pool.misses, pool.evictions, pool.hits) == (2, 1, 6)


@pytest.mark.parametrize("match_order", [False, True])
def test_flux_only_uses_uncached_reference(monkeypatch, capsys, match_order):
    class Fixture(HalfSensitive):
        eos_token_ids = set()

        def set_dtype(self, dtype):
            pass

        def parameters(self):
            return [queue.mx.array(0)]

    model = Fixture()
    monkeypatch.setattr(queue, "load", lambda _: (model, model))
    monkeypatch.setattr(queue, "prompts", lambda *args: ([], [[5], [4]]))
    argv = ["fluxinfer.queue", "--model", "fixture", "--flux-only", "--documents", "1",
            "--queries", "2", "--max-batch", "2", "--token-pattern", "3", "4", "--repeats", "1"]
    if match_order:
        argv.append("--match-order")
    monkeypatch.setattr(sys, "argv", argv)
    queue.main()
    report = json.loads(capsys.readouterr().out)
    assert report["greedy_match"]
    assert report["query_order"] == ([1, 0] if match_order else [0, 1])
    assert report["token_limits"] == ([4, 3] if match_order else [3, 4])
    assert set(report["samples"]) == {"flux_batch", "flux_continuous"}
    assert all(trials[0]["corrected_requests"] == 2 for trials in report["samples"].values())


@pytest.mark.parametrize("reuse", [False, True])
def test_refill_profile_counts_valid_history_only(monkeypatch, reuse):
    from fluxinfer import batched

    pool = queue.PrefixPool(HalfSensitive(), queue.BLOCK, 1)
    inputs = [[0, 1, 2], [2], [1, 2]]
    caps = [5, 2, 1]
    profile = []
    expected = [queue.native(pool.model, p, None, n, ()) for p, n in zip(inputs, caps)]
    ticks = iter([0, 1_000_000, 3_000_000])
    monkeypatch.setattr(batched, "_profile_time", lambda layers=None: next(ticks))
    assert batched.decode_many(pool, inputs, caps, continuous=True, max_batch=2) == expected
    assert batched.decode_many(pool, inputs, caps, continuous=True, max_batch=2,
                               refill_profile=profile, reuse_rows=reuse) == expected
    # Four live FP32 KV pairs survive. The new request contributes one.
    assert profile == [dict(survivors=1, incoming=[2], survivor_bytes=32, reused=reuse,
                            repacked_bytes=8 if reuse else 40,
                            prefill_ms=1, merge_ms=2, stall_ms=3)]


def test_two_increment_fp16_shift_replays_serial_winner():
    class TwoIncrements(ShapeSensitive):
        def __call__(self, x, cache):
            mx = queue.mx
            logits = super().__call__(x, cache)
            if x.shape[0] > 1:
                logits = logits + (x == 5)[:, :, None] * (0.015625 * mx.eye(16)[7])
            return logits.astype(mx.float16)

    pool = queue.PrefixPool(TwoIncrements(), queue.BLOCK, 1)
    stats = {}
    assert queue.decode_many(pool, [[5], [5]], 1, metrics=stats) == [[6], [6]]
    assert stats["corrected_requests"] == 2
