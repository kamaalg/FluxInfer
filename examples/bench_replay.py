"""Alternate replay strategies on the same captured FP16 continuous requests."""
import argparse
from importlib.metadata import version
import json
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import mlx.core as mx
from mlx_lm import load

from fluxinfer import batched, replay
from fluxinfer.engine import pipelined_tail
from fluxinfer.long_context import prompts
from fluxinfer.prefix import PrefixPool
from fluxinfer.queue import native


def sequential(model, layers, last, candidate, eos):
    """Phase 1 control. Generate the entire checked prefix one token at a time."""
    return pipelined_tail(model, layers, last, len(candidate), eos), 0


def benchmark(model, tokenizer, repeats):
    docs = [prompts(tokenizer, 1536, i+1)[1] for i in range(4)]
    inputs = [doc[j] for j in range(12) for doc in docs]
    caps = [n for n in (16, 32, 64, 128)*3 for _ in docs]
    eos = tokenizer.eos_token_ids
    pool = PrefixPool(model, 1536, 120 * 2**20)
    checks = {}

    def record(pool, prompts, outputs, limits, eos, finished, metrics):
        checks.update(finished)

    # Intercept only completed rows. Corrections never feed back into admissions.
    with patch.object(batched, "_replay", record):
        candidates = batched.decode_many(pool, inputs, caps, eos, continuous=True, max_batch=6)
    if not checks:
        raise RuntimeError("No close FP16 decisions captured")
    expected = {i: native(model, inputs[i], None, caps[i], eos) for i in checks}
    strategies = [sequential, replay.verify_prefix]
    samples = {fn.__name__: [] for fn in strategies}
    for trial in range(repeats + 1):
        for fn in strategies[::1 if trial % 2 == 0 else -1]:
            pool = PrefixPool(model, 1536, 120 * 2**20)
            outputs = [seq.copy() for seq in candidates]
            metrics = {}
            elapsed = 0
            with patch.object(replay, "verify_prefix", fn):
                for i, count in checks.items():
                    # Match a resident prefix hit. Time private prefill, verification,
                    # rollback and generation of any corrected suffix.
                    pool.acquire(inputs[i])
                    mx.synchronize()
                    start = perf_counter_ns()
                    batched._replay(pool, inputs, outputs, caps, eos, {i: count}, metrics)
                    mx.synchronize()
                    elapsed += perf_counter_ns() - start
                    if outputs[i] != expected[i]:
                        raise RuntimeError(f"{fn.__name__} mismatch on request {i}")
            if trial:
                samples[fn.__name__].append(elapsed / 1e9)
    return dict(checked_lengths=checks, serial_match=True, repeats=repeats,
                replayed_tokens=metrics["replayed_tokens"],
                corrected_requests=metrics["corrected_requests"],
                median_seconds={k: median(v) for k, v in samples.items()}, seconds=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use a positive repeat count")
    model, tokenizer = load(args.model)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    print(json.dumps(dict(device=mx.device_info()["device_name"], model=args.model,
                          mlx=version("mlx"), mlx_lm=version("mlx-lm"), precision="fp16",
                          measurement="Replay only, warm resident prefixes",
                          **benchmark(model, tokenizer, args.repeats)), indent=2))
