"""Measure verification and drafting on a warm cache at a fixed prefix length."""
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache, can_trim_prompt_cache

from .draft import Drafter


def calibrate(target, draft, depth, repeats=7):
    if depth < 1 or repeats < 1:
        raise ValueError("Positive depth and repeat count required")
    start = perf_counter_ns()
    cache = make_prompt_cache(target)
    drafter = Drafter(draft)
    if not can_trim_prompt_cache(cache):
        raise ValueError("Calibration requires a trimmable target cache")
    prefix = [1] * 32
    for model, state in [(target, cache), (draft, drafter.cache)]:
        model(mx.array([prefix]), cache=state)
        mx.eval([layer.state for layer in state])
    drafter.position = len(prefix)
    gaps = [1, 2, 8, 32, 128]
    verify = [[] for _ in range(depth+1)]
    propose = [[] for _ in range(depth)]
    catch_up = [[] for _ in gaps]

    # Roll back to exactly the same prefix after each synchronized operation.
    # A single unrecorded trial per shape excludes shader compilation.
    for trial in range(repeats+1):
        for k in range(depth+1):
            inputs = mx.array([[1] * (k+1)])
            mx.eval(inputs)
            t = perf_counter_ns()
            mx.argmax(target(inputs, cache=cache)[0], axis=-1).tolist()
            elapsed = perf_counter_ns() - t
            if trim_prompt_cache(cache, k+1) != k+1:
                raise RuntimeError("Target failed to rewind during calibration")
            if trial:
                verify[k].append(elapsed)
        for gap, k, samples in ([(1, i+1, s) for i, s in enumerate(propose)] +
                                [(g, 1, s) for g, s in zip(gaps, catch_up)]):
            history = prefix + [1]*gap
            t = perf_counter_ns()
            drafter.propose(history, k)
            elapsed = perf_counter_ns() - t
            drafter.reconcile(len(prefix)+1)
            if trial:
                samples.append(elapsed)
    return {
        "prefix_tokens": len(prefix), "repeats": repeats,
        "verify_ns": list(map(median, verify)),
        "draft_ns": [0] + list(map(median, propose)),
        "gaps": gaps, "catch_up_ns": list(map(median, catch_up)),
        "calibration_ms": (perf_counter_ns() - start) / 1e6,
    }


def load_or_calibrate(path, identity, measure):
    """Reuse only a matching latency profile. Never overwrite an existing file."""
    path = Path(path)
    if not path.exists():
        profile = measure()
        with path.open("x") as f:
            json.dump({"identity": identity, "profile": profile}, f, indent=2)
        return profile, False

    saved = json.loads(path.read_text())
    if not isinstance(saved, dict) or saved.get("identity") != identity:
        raise ValueError("Timing profile does not match this configuration. Use a new path.")
    profile = saved.get("profile")
    depth = identity["depth"]
    if not isinstance(profile, dict) or profile.get("gaps") != [1, 2, 8, 32, 128]:
        raise ValueError("Invalid profile gap buckets")
    for key, n in [("draft_ns", depth+1), ("verify_ns", depth+1), ("catch_up_ns", 5)]:
        values = profile.get(key)
        if not isinstance(values, list) or len(values) != n:
            raise ValueError(f"Invalid timing count for {key}")
        for i, value in enumerate(values):
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"Invalid timing in {key}")
            zero_cost = key == "draft_ns" and i == 0
            if (zero_cost and value != 0) or (not zero_cost and value <= 0):
                raise ValueError(f"Invalid timing in {key}")
    return profile, True
