"""Frozen cross-model scheduler comparison. Keep the original tuning suite separate."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from random import Random

from examples.bench_adaptive import compare
from examples.bench_request_risk import idle_gate, summarize
from examples.report_long_first import report
from fluxinfer.scheduling import AdaptiveScheduler

# Width, records per source, output caps grouped by source. No tuning-suite prompts.
CASES = {
    "dispatch": (3, 40, [[7, 20], [12, 96, 6], [16, 9], [32, 8]]),
    "inventory": (5, 44, [[8, 18, 64], [24, 12], [80, 6], [9, 12, 16]]),
    "bookings": (4, 38, [[8, 10, 8, 8], [10, 8, 10], [8, 10, 8]]),
    "revisions": (4, 39, [[10, 24], [12, 8, 28], [72, 8], [6, 20]]),
    "transfers": (4, 42, [[88], [10, 14, 32], [64, 8, 18], [8, 10]]),
    "orders": (5, 36, [[14, 8], [112], [12, 8, 28], [9, 6], [12, 20]]),
    "returns": (4, 37, [[72, 10], [8, 64], [12, 16], [80, 8, 24]]),
}
VALIDATION = {
    "shipments": (4, 35, [[12, 6], [18, 8, 16], [104], [10, 15, 6]]),
    "tickets": (4, 40, [[66, 10], [8, 12, 20], [76, 16], [8, 24]]),
    "invoices": (3, 34, [[12, 12, 14], [12, 14], [14, 12, 14]]),
    "amendments": (3, 36, [[12, 18], [68, 12], [10, 8, 24], [16, 6]]),
    "allocations": (5, 39, [[12, 24], [84, 8], [14, 18, 7], [64, 8], [10]]),
    "collections": (4, 43, [[10, 8, 18], [16, 14], [120], [24, 8, 12]]),
    "repairs": (5, 35, [[64, 8], [10, 20], [72, 6], [68, 18], [10, 8]]),
}
VALIDATION_CHAT = [
    "What is a database index?", "Describe a coral reef.", "Name two string instruments.",
    "Write a tiny Python generator.", "What is five squared?", "Spell January in French.",
    "What makes a rainbow?", "Give the next prime after 17.", "Name an element with symbol O.",
    "What is a mnemonic?", "Describe a bicycle in one sentence.", "Tell a joke about a tree.",
]
CHAT = [
    "What is a primary key?", "List three warm colors.", "Write a poem about a kite.",
    "Translate river into Spanish.", "Name a flightless bird.", "Why does ice float?",
    "What does CSV mean?", "How many days are in a leap year?", "Give a Python loop.",
    "What is the capital of Kenya?", "Explain recursion using an example.",
    "Answer with one digit. What is six minus two?",
]


def cases(tokenizer, seed, validation=False):
    rng = Random(seed)

    def encode(text):
        template = tokenizer.apply_chat_template([dict(role="user", content=text)],
                                                  tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(template, add_special_tokens=False)

    for name, (width, count, groups) in (VALIDATION if validation else CASES).items():
        inputs, caps = [], []
        for group in groups:
            source = f"Weekly {name} for branch {rng.randrange(10000)}.\n"
            source += "".join(f"Day {i}: {rng.randrange(100,999)} items, {rng.randrange(10,90)} pending.\n"
                              for i in range(count))
            for j, cap in enumerate(group):
                extra = ""
                if name in ("revisions", "amendments") and j == 1:
                    extra = "".join(f"Correction {i}: remove {rng.randrange(10,90)} pending items.\n"
                                    for i in range(52))
                task = ("Write a detailed audit with numbered findings." if cap >= 64 else
                        ["Give the last count.", "Find the busiest day.", "Sum pending items.",
                         "Give the first count."][j])
                inputs.append(encode(source + extra + task))
                caps.append(cap)
        yield name, 512, width, inputs, caps
    questions = (VALIDATION_CHAT if validation else CHAT).copy()
    rng.shuffle(questions)
    yield ("helpdesk" if validation else "support"), 512, 4, list(map(encode, questions)), [36 if validation else 40]*len(questions)


def assess(data):
    stats = report(data)
    a = stats["adaptive"]
    summary = summarize(data["results"])
    speed = summary["savings_vs_static_pct"]
    summary.update(adaptive_tokens=sum(sum(r["output_lengths"])*data["repeats"]
                                       for r in data["results"]),
                   below_525_ms=a["long_p95_ms"] < 525,
                   saves_at_least_five_pct=speed >= 5,
                   within_compact_peak=a["peak_bytes"] <= stats["previous"]["peak_bytes"],
                   within_original_peak=a["peak_bytes"] <= 1676.13*2**20)
    return summary


def main():
    import mlx.core as mx
    from mlx_lm import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=83147)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--before-cache", action="store_true")
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--wait-for")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one repeat")
    model, tokenizer = load(args.model)
    if getattr(model.args, "quantization", None) or any(
            hasattr(layer, "bits") for layer in model.modules()):
        parser.error("Use unquantized model weights")
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    data = dict(device=mx.device_info()["device_name"], model=Path(args.model).name, validation=args.validation, precision="fp16",
                mlx=version("mlx"), mlx_lm=version("mlx-lm"), repeats=args.repeats,
                seed=args.seed, cache_aware=not args.before_cache,
                contention_check=bool(args.wait_for), results=[])
    modes = dict(fixed={}, continuous=dict(continuous=True),
                 chunked=dict(continuous=True, chunked_prefill=True),
                 previous=dict(scheduler=AdaptiveScheduler(early_wave=False), chunked_prefill=True),
                 adaptive=dict(scheduler=AdaptiveScheduler(cache_aware=not args.before_cache), chunked_prefill=True))
    partial = args.output.with_suffix(".partial")
    for case in cases(tokenizer, args.seed, args.validation):
        row = compare(model, tokenizer.eos_token_ids, case, args.repeats, modes=modes,
                      fresh_scheduler=True, wait_for_idle=idle_gate(args.wait_for))
        row["prompt_lengths"] = list(map(len, case[3]))
        row["input_sha256"] = sha256(json.dumps(case[3]).encode()).hexdigest()
        data["results"].append(row)
        partial.write_text(json.dumps(data, indent=2))
    data["summary"] = assess(data)
    partial.write_text(json.dumps(data, indent=2) + "\n")
    partial.replace(args.output)
    print(data["summary"])


if __name__ == "__main__":
    main()
