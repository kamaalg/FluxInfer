"""Measure an offline request queue with a shared KV budget on both backends."""
import argparse
from importlib.metadata import version
import json
import sys
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step, generation_stream

from .batched import batches, decode_many, prepare
from .engine import decode
from .long_context import prompts, QUESTIONS
from .prefix import BLOCK, PrefixPool


def native(model, prompt, snapshot, limit, eos):
    cache, offset = snapshot.fork(model, prompt) if snapshot else (None, 0)
    result = []
    for token, _ in generate_step(mx.array(prompt[offset:]), model, max_tokens=limit,
                                  prompt_cache=cache, prefill_step_size=BLOCK):
        result.append(token)
        if token in eos:
            break
    mx.synchronize(generation_stream)
    return result


def native_batch(pool, inputs, limit, eos, max_batch, pad):
    from mlx_lm.generate import BatchGenerator

    gen = BatchGenerator(pool.model, max_tokens=limit, stop_tokens=[[i] for i in eos],
                         prefill_batch_size=max_batch, completion_batch_size=max_batch)
    results = [[] for _ in inputs]
    try:
        for indices in batches(pool, inputs, max_batch, pad=pad):
            prompts = [inputs[i] for i in indices]
            uids = gen.insert([p[-1:] for p in prompts], caches=prepare(pool, prompts))
            positions = dict(zip(uids, indices, strict=True))
            while responses := gen.next_generated():
                for r in responses:
                    results[positions[r.uid]].append(r.token)
    finally:
        gen.close()
    mx.synchronize(generation_stream)
    return results


def serial(model, inputs, limit, eos, pool, mode):
    order = range(len(inputs)) if mode == "native_fifo" else pool.order(inputs)
    results = [None]*len(inputs)
    for i in order:
        prompt = inputs[i]
        snapshot = pool.acquire(prompt)
        if mode == "pipeline":
            results[i], _ = decode(model, prompt, limit, eos, "pipeline", prefix=snapshot)
        else:
            results[i] = native(model, prompt, snapshot, limit, eos)
        del snapshot
    return results


def run(model, inputs, limit, eos, pool, mode, max_batch=1, pad=False):
    t0 = perf_counter_ns()
    if mode == "flux_batch":
        results = decode_many(pool, inputs, limit, eos, max_batch=max_batch, pad=pad)
    elif mode == "native_batch":
        results = native_batch(pool, inputs, limit, eos, max_batch, pad)
    else:
        results = serial(model, inputs, limit, eos, pool, mode)
    mx.synchronize()
    elapsed = (perf_counter_ns()-t0)/1e9
    tokens = sum(map(len, results))
    return results, dict(seconds=elapsed, output_tokens=tokens, tokens_per_s=tokens/elapsed,
                         hits=pool.hits, misses=pool.misses, evictions=pool.evictions,
                         resident_bytes=pool.nbytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Dense SmolLM2 checkpoint")
    parser.add_argument("--prefix", type=int, default=1536)
    parser.add_argument("--budget-mib", type=int, default=120)
    parser.add_argument("--documents", type=int, default=4)
    parser.add_argument("--queries", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-batch", type=int, default=1)
    parser.add_argument("--pad", action="store_true", help="Batch different lengths within a document")
    args = parser.parse_args()
    if args.pad and args.max_batch < 2:
        parser.error("--pad requires --max-batch greater than one")
    if min(args.max_batch, args.prefix, args.documents, args.queries, args.tokens, args.repeats,
           args.budget_mib) < 1 or args.prefix % BLOCK or args.queries > len(QUESTIONS):
        parser.error("Use positive limits, a prefix divisible by 512 and at most 16 queries")
    model, tokenizer = load(args.model)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    docs = [prompts(tokenizer, args.prefix, i+1)[1] for i in range(args.documents)]
    inputs = [doc[j] for j in range(args.queries) for doc in docs]
    budget = args.budget_mib * 2**20
    modes = ["native_fifo", "native_grouped", "pipeline"]
    if args.max_batch > 1:
        modes = ["native_grouped", "native_batch", "flux_batch"]
    samples = {mode: [] for mode in modes}
    expected = None
    for mode in modes:
        run(model, inputs[:1], 8, tokenizer.eos_token_ids,
            PrefixPool(model, args.prefix, budget), mode, args.max_batch, args.pad)
    for i in range(args.repeats):
        shift = i % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            output, record = run(model, inputs, args.tokens, tokenizer.eos_token_ids,
                                 PrefixPool(model, args.prefix, budget), mode, args.max_batch, args.pad)
            if expected is None:
                expected = output
            if output != expected:
                request = next(j for j, pair in enumerate(zip(output, expected))
                               if pair[0] != pair[1])
                raise RuntimeError(f"Greedy mismatch on request {request} for {mode}")
            samples[mode].append(record)
            print(mode, round(record["seconds"], 3), file=sys.stderr, flush=True)
    print(json.dumps({"device": mx.device_info()["device_name"], "mlx": version("mlx"),
                      "mlx_lm": version("mlx-lm"), "target_precision": "fp16",
                      "settings": vars(args), "input_lengths": list(map(len, inputs)),
                      "output_lengths": list(map(len, expected)), "greedy_match": True,
                      "samples": samples}, indent=2))


if __name__ == "__main__":
    main()
