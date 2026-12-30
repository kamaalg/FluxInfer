"""Run a raw completion or compare greedy decoding paths on identical inputs."""
import argparse
import json
from importlib.metadata import version
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

from .draft import check_tokenizers
from .engine import decode


CASES = {
    "periodic": "A B C " * 12 + "A B C",
    "code": "def square(x):\n    return x * x\n\ndef cube(x):\n    return",
    "prose": "In a small town by the sea, a young scientist discovered",
    "copy": "Repeat this sentence exactly three times:\n" +
            "The quick brown fox jumps over the lazy dog.\n" * 2 + "The quick brown",
}


def native(model, prompt, limit, eos):
    tokens = []
    for token, _ in generate_step(mx.array(prompt), model, max_tokens=limit):
        tokens.append(token)
        if token in eos:
            break
    return tokens, []


def benchmark(model, tokenizer, args, draft=None):
    modes = ["native", "greedy", "fixed", "adaptive"]
    if draft is not None:
        modes += ["neural", "hybrid"]
    results = {}
    for name, text in CASES.items():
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
                    tokens, trace = decode(model, prompt, args.tokens, eos, mode, args.depth, draft)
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
                        "ms": elapsed, "steps": len(trace) if trace else len(tokens)-1,
                        "drafted": sum(t["drafted"] for t in trace),
                        "accepted": sum(t["accepted"] for t in trace),
                        "rolled_back": sum(t["rollback"] for t in trace),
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
        "draft": args.draft, "depth": args.depth, "repeats": args.repeats, "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local MLX model directory or HF ID")
    parser.add_argument("--draft", help="Smaller MLX model with an identical vocabulary")
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--mode", choices=("greedy", "fixed", "adaptive", "neural", "hybrid"), default="adaptive")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--trace", action="store_true")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--benchmark", action="store_true")
    action.add_argument("--prompt")
    args = parser.parse_args()
    if min(args.tokens, args.depth, args.repeats) <= 0:
        parser.error("Token, depth and repetition limits must be positive")
    if not args.benchmark and bool(args.draft) != (args.mode in ("neural", "hybrid")):
        parser.error("Use --draft with --mode neural or hybrid")
    model, tokenizer = load(args.model)
    draft = None
    if args.draft:
        draft, draft_tokenizer = load(args.draft)
        check_tokenizers(tokenizer, draft_tokenizer)
    if args.benchmark:
        print(json.dumps(benchmark(model, tokenizer, args, draft), indent=2))
    else:
        tokens, trace = decode(model, tokenizer.encode(args.prompt), args.tokens,
                               tokenizer.eos_token_ids, args.mode, args.depth, draft)
        print(tokenizer.decode(tokens))
        if args.trace:
            print(json.dumps(trace, indent=2))


if __name__ == "__main__":
    main()
