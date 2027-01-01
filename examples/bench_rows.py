"""Compare full repacking with vacant-row replacement against uncached serial IDs."""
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
from fluxinfer.queue import native, mismatches


def benchmark(model, tokenizer, prefix, widths, repeats, documents, pattern):
    docs = [prompts(tokenizer, prefix, i+1)[1] for i in range(documents)]
    inputs = [doc[q] for q in range(12) for doc in docs]
    caps = [pattern[q % len(pattern)] for q in range(12) for _ in docs]
    budget = prefix * 40960 * 2
    eos = tokenizer.eos_token_ids
    expected = [native(model, p, None, n, eos) for p, n in zip(inputs, caps, strict=True)]

    def run(width, reuse, profile=None):
        pool = PrefixPool(model, prefix, budget)
        metrics = {}
        mx.reset_peak_memory()
        start = perf_counter_ns()
        output = decode_many(pool, inputs, caps, eos, continuous=True, max_batch=width,
                             reuse_rows=reuse, metrics=metrics, refill_profile=profile)
        mx.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e9
        if output != expected:
            raise RuntimeError(f"{prefix=} {width=} {reuse=} {mismatches(output, expected)[0]}")
        return dict(seconds=elapsed, peak_bytes=mx.get_peak_memory(), **metrics)

    for width in widths:
        samples = {"repack": [], "reuse": []}
        profiles = {}
        for reuse, name in enumerate(samples):
            profile = []
            run(width, bool(reuse), profile)
            profiles[name] = profile
        for trial in range(repeats):
            for name in list(samples)[::1 if trial % 2 == 0 else -1]:
                samples[name].append(run(width, name == "reuse"))
        medians = {name: median(r["seconds"] for r in rows) for name, rows in samples.items()}
        print(prefix, width, medians, samples["reuse"][0]["reused_refills"], file=sys.stderr,
              flush=True)
        yield dict(prefix=prefix, width=width, budget_bytes=budget, serial_match=True,
                   output_tokens=sum(map(len, expected)), median_seconds=medians,
                   samples=samples, profiles=profiles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--long", action="store_true", help="Run the 48-request long control")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use a positive repeat count")
    model, tokenizer = load(args.model)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    prefixes = [1536] if args.long else [512, 1536, 3072]
    widths = [6] if args.long else [2, 4, 6, 8]
    documents = 4 if args.long else 1
    pattern = [16, 32, 64, 128] if args.long else [4, 8, 12, 24]
    results = [record for prefix in prefixes for record in
               benchmark(model, tokenizer, prefix, widths, args.repeats, documents, pattern)]
    print(json.dumps(dict(device=mx.device_info()["device_name"], model=args.model,
                          mlx=version("mlx"), mlx_lm=version("mlx-lm"), precision="fp16",
                          documents=documents, queries=12, token_pattern=pattern,
                          repeats=args.repeats, results=results), indent=2))
