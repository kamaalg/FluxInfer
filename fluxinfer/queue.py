"""Measure an offline request queue with a shared KV budget on both backends."""
import argparse
from dataclasses import dataclass
from importlib.metadata import version
from itertools import islice
import json
import sys
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step, generation_stream

from .batched import batches, decode_many, prepare, token_limits
from .engine import decode
from .long_context import prompts, QUESTIONS
from .prefix import BLOCK, PrefixPool


@dataclass
class ScoreProbe:
    """Retain one row of scores at a chosen output index during diagnostic replay."""
    position: int
    scores: mx.array | None = None

    def summary(self, selected, kind):
        values = self.scores.tolist()
        other = max((i for i in range(len(values)) if i != selected), key=values.__getitem__)
        return dict(kind=kind, selected=selected, score=values[selected], runner_up=other,
                    runner_up_score=values[other], margin=values[selected] - values[other])


def native(model, prompt, snapshot, limit, eos, *, probe=None):
    cache, offset = snapshot.fork(model, prompt) if snapshot else (None, 0)
    result = []
    for token, scores in generate_step(mx.array(prompt[offset:]), model, max_tokens=limit,
                                       prompt_cache=cache, prefill_step_size=BLOCK):
        if probe is not None and len(result) == probe.position:
            probe.scores = scores
        result.append(token)
        if token in eos:
            break
    mx.synchronize(generation_stream)
    return result


def native_batch(pool, inputs, limit, eos, max_batch, pad, *, continuous=False, metrics=None,
                 probes=None):
    from mlx_lm.generate import BatchGenerator

    limits = token_limits(limit, len(inputs))
    gen = BatchGenerator(pool.model, stop_tokens=[[i] for i in eos],
                         prefill_batch_size=max_batch, completion_batch_size=max_batch)
    results = [[] for _ in inputs]
    positions = {}
    generation_steps = 0

    def insert(indices):
        if indices:
            prompts = [inputs[i] for i in indices]
            uids = gen.insert([p[-1:] for p in prompts], caches=prepare(pool, prompts),
                              max_tokens=[limits[i] for i in indices])
            positions.update(zip(uids, indices, strict=True))

    def drain(waiting=None):
        nonlocal generation_steps
        while responses := gen.next_generated():
            generation_steps += 1
            finished = 0
            for r in responses:
                index = positions[r.uid]
                if probes and (probe := probes.get(index)) and len(results[index]) == probe.position:
                    probe.scores = r.logprobs
                results[index].append(r.token)
                if r.finish_reason is not None:
                    del positions[r.uid]
                    finished += 1
            if waiting is not None and finished:
                insert(list(islice(waiting, finished)))

    try:
        if continuous:
            # MLX-LM admits replacements before returning completions.
            # Keep one extra batch ready so it can fill all available slots.
            waiting = pool.order(inputs, limits=limits)
            insert(list(islice(waiting, 2 * max_batch)))
            drain(waiting)
        else:
            for indices in batches(pool, inputs, max_batch, pad=pad):
                insert(indices)
                drain()
        if metrics is not None:
            metrics["generation_steps"] = generation_steps
    finally:
        gen.close()
    mx.synchronize(generation_stream)
    return results


def serial(model, inputs, limit, eos, pool, mode):
    limits = token_limits(limit, len(inputs))
    order = range(len(inputs)) if mode == "native_fifo" else pool.order(inputs)
    results = [None]*len(inputs)
    for i in order:
        prompt = inputs[i]
        snapshot = pool.acquire(prompt)
        if mode == "pipeline":
            results[i], _ = decode(model, prompt, limits[i], eos, "pipeline", prefix=snapshot)
        else:
            results[i] = native(model, prompt, snapshot, limits[i], eos)
        del snapshot
    return results


def run(model, inputs, limit, eos, pool, mode, max_batch=1, pad=False):
    metrics = {}
    t0 = perf_counter_ns()
    if mode in ("flux_batch", "flux_continuous"):
        results = decode_many(pool, inputs, limit, eos, max_batch=max_batch, pad=pad,
                              continuous=mode == "flux_continuous", metrics=metrics)
    elif mode in ("native_batch", "native_continuous"):
        results = native_batch(pool, inputs, limit, eos, max_batch, pad,
                               continuous=mode == "native_continuous", metrics=metrics)
    elif mode in ("native_fifo", "native_grouped", "pipeline"):
        results = serial(model, inputs, limit, eos, pool, mode)
    else:
        raise ValueError(f"Unknown queue mode: {mode}")
    mx.synchronize()
    elapsed = (perf_counter_ns()-t0)/1e9
    tokens = sum(map(len, results))
    return results, dict(seconds=elapsed, output_tokens=tokens, tokens_per_s=tokens/elapsed,
                         hits=pool.hits, misses=pool.misses, evictions=pool.evictions,
                         resident_bytes=pool.nbytes, **metrics)


def mismatches(output, expected):
    """Record the first differing token of each divergent request, including early EOS."""
    differences = []
    for i, (actual, reference) in enumerate(zip(output, expected, strict=True)):
        if actual == reference:
            continue
        pos = next((k for k, (a, b) in enumerate(zip(actual, reference)) if a != b),
                   min(len(actual), len(reference)))
        differences.append(dict(request=i, token=pos,
                                actual=actual[pos] if pos < len(actual) else None,
                                expected=reference[pos] if pos < len(reference) else None))
    return differences


def inspect_scores(model, inputs, limits, eos, expected, mode, differences, pool, max_batch):
    """Replay a failed queue with unchanged membership and check both histories."""
    probes = {d["request"]: ScoreProbe(d["token"]) for d in differences
              if d["actual"] is not None and d["expected"] is not None}
    if not probes:
        return
    continuous = mode.endswith("_continuous")
    if mode.startswith("native_"):
        replay = native_batch(pool, inputs, limits, eos, max_batch, True,
                              continuous=continuous, probes=probes)
        kind = "logprobs"
    else:
        replay = decode_many(pool, inputs, limits, eos, max_batch=max_batch, pad=True,
                             continuous=continuous, probes=probes)
        kind = "logits"
    for diff in differences:
        i, pos = diff["request"], diff["token"]
        if i not in probes:
            continue
        # Serial replay generates its own history one token at a time. Combining
        # previous outputs into the prompt would change prefill shapes.
        serial_probe = ScoreProbe(pos)
        reference = native(model, inputs[i], None, pos + 1, eos, probe=serial_probe)
        same = (reference == expected[i][:pos+1] and
                replay[i][:pos+1] == reference[:pos] + [diff["actual"]])
        diff["reproduced"] = same
        if same:
            diff["serial_scores"] = serial_probe.summary(diff["expected"], "logprobs")
            diff["batch_scores"] = probes[i].summary(diff["actual"], kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Dense SmolLM2 checkpoint")
    parser.add_argument("--prefix", type=int, default=1536)
    parser.add_argument("--budget-mib", type=int, default=120)
    parser.add_argument("--documents", type=int, default=4)
    parser.add_argument("--queries", type=int, default=6)
    caps = parser.add_mutually_exclusive_group()
    caps.add_argument("--tokens", type=int, help="Shared output cap (default 128)")
    caps.add_argument("--token-pattern", type=int, nargs="+", help="Cycle output caps by query")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-batch", type=int, default=1)
    parser.add_argument("--pad", action="store_true", help="Batch different lengths within a document")
    parser.add_argument("--continuous", action="store_true",
                        help="Compare both continuous backends and fixed padded batches")
    parser.add_argument("--flux-only", action="store_true",
                        help="Validate both FluxInfer schedules against uncached serial MLX-LM")
    parser.add_argument("--match-order", action="store_true",
                        help="Submit longer caps first so fixed and continuous admissions agree")
    parser.add_argument("--profile-refills", action="store_true",
                        help="Profile continuous refills in an extra synchronized validation pass")
    parser.add_argument("--diagnose", action="store_true",
                        help="Check other backends after a mismatch and exclude failed timings")
    parser.add_argument("--inspect-scores", action="store_true",
                        help="Replay failed queues after timing to inspect competing token scores")
    args = parser.parse_args()
    if args.flux_only:
        args.continuous = True
    if args.match_order and not args.continuous:
        parser.error("--match-order requires --continuous or --flux-only")
    if args.profile_refills and not args.continuous:
        parser.error("--profile-refills requires --continuous or --flux-only")
    if args.inspect_scores:
        args.diagnose = True
    if args.diagnose and not args.continuous:
        parser.error("--diagnose requires --continuous for an uncached reference")
    if args.continuous:
        args.pad = True
    if args.pad and args.max_batch < 2:
        parser.error("--pad and --continuous require --max-batch greater than one")
    if args.tokens is None and not args.token_pattern:
        args.tokens = 128
    pattern = args.token_pattern or [args.tokens]
    if min(args.max_batch, args.prefix, args.documents, args.queries, *pattern, args.repeats,
           args.budget_mib) < 1 or args.prefix % BLOCK or args.queries > len(QUESTIONS):
        parser.error("Use positive limits, a prefix divisible by 512 and at most 16 queries")
    model, tokenizer = load(args.model)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    docs = [prompts(tokenizer, args.prefix, i+1)[1] for i in range(args.documents)]
    queries = list(range(args.queries))
    query_caps = [pattern[j % len(pattern)] for j in queries]
    if args.match_order:
        queries.sort(key=query_caps.__getitem__, reverse=True)
    inputs = [doc[j] for j in queries for doc in docs]
    limits = [query_caps[j] for j in queries for _ in docs]
    budget = args.budget_mib * 2**20
    modes = ["native_fifo", "native_grouped", "pipeline"]
    if args.max_batch > 1:
        modes = ["native_grouped", "native_batch", "flux_batch"]
    expected = None
    warm = inputs[:1]
    warm_caps = [8]
    if args.continuous:
        modes = ["native_batch", "flux_batch", "native_continuous", "flux_continuous"]
        if args.flux_only:
            modes = ["flux_batch", "flux_continuous"]
        # Use an independent serial oracle without the shared-prefix implementation.
        expected = [native(model, p, None, n, tokenizer.eos_token_ids)
                    for p, n in zip(inputs, limits, strict=True)]
        warm = inputs[:args.max_batch + 1]
        warm_caps = [8 if i % 2 else 4 for i in range(len(warm))]
    samples = {mode: [] for mode in modes}
    failures = {}
    for mode in modes:
        run(model, warm, warm_caps, tokenizer.eos_token_ids,
            PrefixPool(model, args.prefix, budget), mode, args.max_batch, args.pad)
    for i in range(args.repeats):
        shift = i % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            if mode in failures:
                continue
            mx.reset_peak_memory()
            output, record = run(model, inputs, limits, tokenizer.eos_token_ids,
                                 PrefixPool(model, args.prefix, budget), mode, args.max_batch, args.pad)
            record["peak_bytes"] = mx.get_peak_memory()
            if expected is None:
                expected = output
            if output != expected:
                differences = mismatches(output, expected)
                first = differences[0]
                message = (f"Greedy mismatch for {mode}, request {first['request']}, "
                           f"token {first['token']}: got {first['actual']}, "
                           f"expected {first['expected']}")
                if not args.diagnose:
                    raise RuntimeError(message)
                failures[mode] = dict(trial=i + 1, differences=differences)
                del samples[mode]
                print(message, f"({len(differences)} mismatched requests)", file=sys.stderr,
                      flush=True)
                continue
            samples[mode].append(record)
            print(mode, round(record["seconds"], 3), file=sys.stderr, flush=True)
    refill_profile = None
    if args.profile_refills and "flux_continuous" not in failures:
        refill_profile = []
        output = decode_many(PrefixPool(model, args.prefix, budget), inputs, limits,
                             tokenizer.eos_token_ids, max_batch=args.max_batch,
                             continuous=True, refill_profile=refill_profile)
        if output != expected:
            raise RuntimeError(f"Refill profile mismatch: {mismatches(output, expected)[0]}")
    if args.inspect_scores:
        for mode, failure in failures.items():
            print(f"Inspecting {mode} scores outside timing", file=sys.stderr, flush=True)
            inspect_scores(model, inputs, limits, tokenizer.eos_token_ids, expected, mode,
                           failure["differences"], PrefixPool(model, args.prefix, budget),
                           args.max_batch)
    print(json.dumps({"device": mx.device_info()["device_name"], "mlx": version("mlx"),
                      "mlx_lm": version("mlx-lm"), "target_precision": "fp16",
                      "settings": vars(args), "query_order": queries,
                      "refill_profile": refill_profile,
                      "input_lengths": list(map(len, inputs)),
                      "token_limits": limits, "output_lengths": list(map(len, expected)),
                      "greedy_match": not failures, "failures": failures, "samples": samples},
                     indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
