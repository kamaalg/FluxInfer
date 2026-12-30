"""Paired multi-request benchmark with a shared document and different tasks."""
import argparse
from importlib.metadata import version
import json
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

from .draft import check_tokenizers
from .engine import decode
from .prefix import BLOCK, PrefixCache
from .profile import calibrate


QUESTIONS = (
    "Summarize the pattern of arrivals and departures in the first twenty days.",
    "Describe how to calculate the daily net change, then show three examples.",
    "Write a Python parser for the records. Start with a function definition.",
    "Which dates have fewer arrivals than departures? Explain the calculation.",
    "Convert the first ten rows to JSON. Use a list of objects.",
    "Write a SQL schema and three example insert statements for the data.",
    "Explain how you would test a parser for missing or duplicated days.",
    "List each of the first fifteen days with the number of arrivals.",
    "Produce a markdown table with columns for day and net traffic.",
    "Calculate the mean number of departures for days 1 through 7.",
    "Write a Python generator that yields a running weekly average.",
    "What would a spike in arrivals mean for staffing? Give a detailed answer.",
    "Write a memo to the station manager about the first ten days.",
    "Convert days 8 through 18 to a CSV with the original field names.",
    "Give step by step instructions to plot both series with matplotlib.",
    "Write unit tests for a function that returns the busiest day.",
)


def prompts(tokenizer, size, station=0):
    def encode(text, query):
        messages = [{"role": "user", "content": text + "\n" + query}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(formatted, add_special_tokens=False)

    text = "Rail station traffic log. Each row describes one day.\n"
    if station:
        text = f"Station {station}. " + text
    i = 1
    while len(encode(text, "")) < size + 16:
        text += f"Day {i}: arrivals {100+(i*17+station*5)%83}, departures {90+(i*23+station*7)%91}.\n"
        i += 1
    inputs = [encode(text, question) for question in QUESTIONS]
    prefix = inputs[0][:size]
    if any(ids[:size] != prefix for ids in inputs):
        raise ValueError("Template does not yield a common token prefix")
    return prefix, inputs


def reference(model, prompt, limit, eos):
    result = []
    for token, _ in generate_step(mx.array(prompt), model, max_tokens=limit,
                                  prefill_step_size=BLOCK):
        result.append(token)
        if token in eos:
            break
    mx.synchronize()
    return result


def benchmark(model, tokenizer, draft, args):
    prefix, inputs = prompts(tokenizer, args.prefix)
    profile = calibrate(model, draft, args.depth)
    eos = tokenizer.eos_token_ids
    # Initialize both execution paths before measuring snapshot setup.
    warm = inputs[0]
    decode(model, warm, 8, eos, "guarded", args.depth, draft, profile)
    mx.synchronize()
    start = perf_counter_ns()
    snapshot = PrefixCache(model, prefix)
    mx.synchronize()
    build_ms = (perf_counter_ns()-start)/1e6
    decode(model, warm, 8, eos, "guarded", args.depth, draft, profile, prefix=snapshot)

    results = []
    for i, query in enumerate(QUESTIONS):
        prompt = inputs[i]
        expected = reference(model, prompt, args.tokens, eos)
        samples = {"uncached": [], "cached": []}
        for trial in range(args.repeats):
            for mode in list(samples)[::1 if (i+trial)%2 == 0 else -1]:
                metrics = {}
                mx.synchronize()
                start = perf_counter_ns()
                output, trace = decode(model, prompt, args.tokens, eos, "guarded", args.depth,
                                       draft, profile, prefix=snapshot if mode == "cached" else None,
                                       metrics=metrics)
                mx.synchronize()
                metrics["ms"] = (perf_counter_ns()-start)/1e6
                if output != expected:
                    raise RuntimeError(f"Greedy mismatch on request {i}, {mode}, trial {trial}")
                metrics["replayed"] = sum(t["replayed"] for t in trace)
                samples[mode].append(metrics)
        results.append({"question": query, "prompt_tokens": len(prompt),
                        "generated": len(expected), "greedy_match": True, "samples": samples})
    totals = {mode: {key: sum(median(s[key] for s in case["samples"][mode])
                              for case in results) for key in ("ms", "first_token_ms")}
              for mode in ("uncached", "cached")}
    return {"device": mx.device_info()["device_name"], "mlx": version("mlx"),
            "mlx_lm": version("mlx-lm"), "settings": vars(args), "profile": profile,
            "cache_bytes": snapshot.nbytes, "build_ms": build_ms,
            "sum_of_medians": totals, "requests": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--prefix", type=int, default=1536)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.prefix % BLOCK or min(args.prefix, args.depth, args.tokens, args.repeats) < 1:
        parser.error("Use positive sizes and a prefix divisible by 512")
    model, tokenizer = load(args.model)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    draft, other = load(args.draft)
    check_tokenizers(tokenizer, other)
    print(json.dumps(benchmark(model, tokenizer, draft, args), indent=2))


if __name__ == "__main__":
    main()
