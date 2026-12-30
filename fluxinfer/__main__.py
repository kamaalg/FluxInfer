"""Run a raw completion or compare greedy decoding paths on identical inputs."""
import argparse
import json
from importlib.metadata import version
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.generate import generate_step

from .draft import check_tokenizers
from .engine import decode
from .profile import calibrate, load_or_calibrate


CASES = {
    "periodic": "A B C " * 12 + "A B C",
    "code": "def square(x):\n    return x * x\n\ndef cube(x):\n    return",
    "prose": "In a small town by the sea, a young scientist discovered",
    "copy": "Repeat this sentence exactly three times:\n" +
            "The quick brown fox jumps over the lazy dog.\n" * 2 + "The quick brown",
}


EXTENDED = {
    **CASES,
    "json": '[{"id":1,"status":"ok"},{"id":2,"status":"ok"},{"id":3,"status":"ok"},',
    "sql": "SELECT city, COUNT(*) AS residents FROM customers GROUP BY city",
    "function": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
    "list": "The first ten prime numbers are 2, 3, 5, 7, 11,",
    "recipe": "To make a simple tomato soup, begin by chopping",
    "dialogue": "Maya asked, \"Where did you leave the map?\" Leo looked around and",
    "technical": "When a database index no longer fits into main memory,",
    "translation": "English: The train leaves at eight.\nFrench: Le train part",
}


def native(model, prompt, limit, eos):
    tokens = []
    for token, _ in generate_step(mx.array(prompt), model, max_tokens=limit):
        tokens.append(token)
        if token in eos:
            break
    return tokens, []


def benchmark(model, tokenizer, args, draft=None, profile=None):
    modes = ["native", "greedy", "fixed", "adaptive", "pipeline"]
    if draft is not None:
        modes += ["neural", "hybrid"]
    if profile:
        modes = (["native", "calibrated", "guarded"] if args.mode == "guarded"
                 else ["native", "fixed", "hybrid", "calibrated"])
    results = {}
    prompts = EXTENDED if args.extended else CASES
    for name, text in prompts.items():
        prompt = tokenizer.encode(text)
        eos = tokenizer.eos_token_ids
        runs = {key: [] for key in modes}
        reference = None
        for i in range(args.repeats + 1):
            shift = i % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                mx.synchronize()
                start = perf_counter_ns()
                if mode == "native":
                    tokens, trace = native(model, prompt, args.tokens, eos)
                else:
                    tokens, trace = decode(model, prompt, args.tokens, eos, mode, args.depth, draft, profile)
                mx.synchronize()
                elapsed = (perf_counter_ns() - start) / 1e6
                if reference is None:
                    reference = tokens
                if tokens != reference:
                    index = next((j for j, pair in enumerate(zip(tokens, reference))
                                  if pair[0] != pair[1]), min(len(tokens), len(reference)))
                    raise RuntimeError(f"{name}/{mode}: first token mismatch at {index}")
                if i:  # First pass warms each path.
                    runs[mode].append({
                        "ms": elapsed, "steps": sum(t["committed"] if t["source"] == "pipeline" else 1
                                                    for t in trace) if trace else len(tokens)-1,
                        "drafted": sum(t["drafted"] for t in trace),
                        "accepted": sum(t["accepted"] for t in trace),
                        "rolled_back": sum(t["rollback"] for t in trace),
                        "pipeline_tokens": sum(t["committed"] for t in trace if t["source"] == "pipeline"),
                        "replayed_tokens": sum(t["replayed"] for t in trace),
                        "lookup_rounds": sum(t["source"] == "lookup" for t in trace),
                        "neural_rounds": sum(t["source"] == "neural" for t in trace),
                        "draft_rollback": sum(t["draft_rollback"] for t in trace),
                        "catch_up": sum(t["catch_up"] for t in trace),
                    })
        results[name] = {
            "prompt": text, "token_ids": reference, "greedy_match": True,
            "median_ms": {m: median(r["ms"] for r in runs[m]) for m in modes},
            "samples": runs,
        }
    return {
        "device": mx.device_info()["device_name"], "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"), "model": args.model, "limit": args.tokens,
        "precision": args.precision, "profile": profile, "draft": args.draft, "depth": args.depth, "repeats": args.repeats, "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local MLX model directory or HF ID")
    parser.add_argument("--draft", help="Smaller MLX model with an identical vocabulary")
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--mode", choices=("pipeline", "greedy", "fixed", "adaptive", "neural",
                                           "hybrid", "calibrated", "guarded"), default="adaptive")
    parser.add_argument("--profile-cache", help="Create or reuse a matching local timing JSON file")
    parser.add_argument("--precision", choices=("checkpoint", "fp16"), default="checkpoint",
                        help="Optionally cast the dense target for every mode, including native")
    parser.add_argument("--extended", action="store_true", help="Benchmark twelve prompts")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--trace", action="store_true")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--benchmark", action="store_true")
    action.add_argument("--prompt")
    args = parser.parse_args()
    if min(args.tokens, args.depth, args.repeats) <= 0:
        parser.error("Token, depth and repetition limits must be positive")
    if args.profile_cache and args.mode not in ("calibrated", "guarded"):
        parser.error("--profile-cache requires calibrated or guarded mode")
    if args.extended and not args.benchmark:
        parser.error("--extended requires --benchmark")
    if args.mode in ("neural", "hybrid", "calibrated", "guarded") and not args.draft:
        parser.error("This mode requires --draft")
    if not args.benchmark and args.draft and args.mode not in ("neural", "hybrid", "calibrated", "guarded"):
        parser.error("Use --draft with neural, hybrid, calibrated or guarded mode")
    model, tokenizer = load(args.model)
    if args.precision == "fp16":
        if any(p.dtype == mx.uint32 for _, p in tree_flatten(model.parameters())):
            parser.error("Use a dense target with --precision fp16")
        model.set_dtype(mx.float16)
        mx.eval(model.parameters())
    draft = None
    if args.draft:
        draft, draft_tokenizer = load(args.draft)
        check_tokenizers(tokenizer, draft_tokenizer)
    profile = None
    if args.mode in ("calibrated", "guarded"):
        def measure():
            return calibrate(model, draft, args.depth)

        if args.profile_cache:
            identity = {
                "schema": 1, "device": mx.device_info()["device_name"],
                "mlx": version("mlx"), "mlx_lm": version("mlx-lm"),
                "target": args.model, "draft": args.draft,
                "precision": args.precision, "depth": args.depth,
            }
            try:
                profile, reused = load_or_calibrate(args.profile_cache, identity, measure)
            except (ValueError, OSError) as error:
                parser.error(str(error))
            profile["reused"] = reused
        else:
            profile = measure()
    if args.benchmark:
        print(json.dumps(benchmark(model, tokenizer, args, draft, profile), indent=2))
    else:
        tokens, trace = decode(model, tokenizer.encode(args.prompt), args.tokens,
                               tokenizer.eos_token_ids, args.mode, args.depth, draft, profile)
        print(tokenizer.decode(tokens))
        if args.trace:
            print(json.dumps(trace, indent=2))


if __name__ == "__main__":
    main()
