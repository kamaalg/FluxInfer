"""Compare offline schedulers on fresh pools against uncached serial greedy IDs."""
from copy import deepcopy
import argparse
from importlib.metadata import version
import json
from statistics import median
import sys
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm import load

from fluxinfer.batched import decode_many
from fluxinfer.long_context import prompts
from fluxinfer.prefix import PrefixPool
from fluxinfer.queue import mismatches, native
from fluxinfer.scheduling import AdaptiveScheduler


def workloads(tokenizer, long, short):
    if long or short:
        prefix = 1536 if long else 512
        pattern = (16, 32, 64, 128) if long else (4, 8, 12, 24)
        docs = [prompts(tokenizer, prefix, i+1)[1] for i in range(4)]
        yield ("long" if long else "short"), prefix, 6, [
            d[q] for q in range(12) for d in docs], [n for n in pattern*3 for _ in docs]
        return
    docs = [prompts(tokenizer, 1536, station)[1] for station in (7, 8, 9)]
    yield "uniform", 1536, 4, [d[q] for q in range(12, 16) for d in docs], [12]*12
    yield "mixed", 1536, 4, [d[q] for q in (12, 13, 14, 15, 11) for d in docs], [
        n for n in (4, 16, 8, 32, 12) for _ in docs]
    questions = ["What is 3 + 2? Reply with a single digit.", "Name a color.",
                 "What does CPU stand for?", "Translate hello into French.",
                 "Answer yes or no. Is snow cold?", "Give the first 20 primes.",
                 "What is the capital of Italy?", "List the planets in our solar system.",
                 "What is 6 times 8?", "Write one line of Python to print 42.",
                 "Explain what a cache does.", "Complete the phrase: To be or not to"]
    inputs = [tokenizer.encode(tokenizer.apply_chat_template(
        [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True),
        add_special_tokens=False) for q in questions]
    yield "short_answers", 512, 4, inputs, [32]*len(inputs)


def compare(model, eos, case, repeats, *, modes=None, fresh_scheduler=False, wait_for_idle=None):
    name, prefix, width, inputs, caps = case
    expected = [native(model, p, None, n, eos) for p, n in zip(inputs, caps, strict=True)]
    if modes is None:
        modes = dict(fixed={}, continuous=dict(continuous=True),
                     chunked=dict(continuous=True, chunked_prefill=True),
                     adaptive=dict(scheduler=AdaptiveScheduler(), chunked_prefill=True))
    samples = {mode: [] for mode in modes}
    warmup = {}
    for trial in range(repeats+1):
        order = list(modes)
        shift = trial % len(order)
        for mode in order[shift:] + order[:shift]:
            conflicts = 0
            while True:
                if wait_for_idle:
                    wait_for_idle()
                pool = PrefixPool(model, prefix, prefix*40960*2)
                record = {}
                mx.reset_peak_memory()
                start = perf_counter_ns()
                options = modes[mode]
                if fresh_scheduler and "scheduler" in options:
                    options = dict(options, scheduler=deepcopy(options["scheduler"]))
                output = decode_many(pool, inputs, caps, eos, max_batch=width, pad=True,
                                     metrics=record, **options)
                mx.synchronize()
                record.update(seconds=(perf_counter_ns()-start)/1e9, peak_bytes=mx.get_peak_memory(),
                              misses=pool.misses)
                if output != expected:
                    raise RuntimeError(f"{name} {mode} {mismatches(output, expected)[0]}")
                if not wait_for_idle or not wait_for_idle():
                    break
                # Only retry for observed external contention, never elapsed time.
                conflicts += 1
            if wait_for_idle:
                record["overlap_retries"] = conflicts
            if trial:
                samples[mode].append(record)
            else:
                warmup[mode] = record
            print(name, trial, mode, record["schedule"], round(record["seconds"], 3),
                  record["staged_chunks"], file=sys.stderr, flush=True)
    return dict(name=name, prefix=prefix, width=width, caps=caps, serial_match=True,
                output_lengths=list(map(len, expected)), warmup=warmup, samples=samples,
                median_seconds={m: median(r["seconds"] for r in rows) for m, rows in samples.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeats", type=int, default=4)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--long", action="store_true")
    cases.add_argument("--short", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use a positive repeat count")
    model, tokenizer = load(args.model)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    results = [compare(model, tokenizer.eos_token_ids, case, args.repeats)
               for case in workloads(tokenizer, args.long, args.short)]
    print(json.dumps(dict(device=mx.device_info()["device_name"], model=args.model,
                          mlx=version("mlx"), mlx_lm=version("mlx-lm"), precision="fp16",
                          repeats=args.repeats, results=results), indent=2))
