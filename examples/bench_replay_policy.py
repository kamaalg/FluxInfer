"""A/B replay forecasting with independent policy state and serial validation."""
import argparse
from importlib.metadata import version
import json

import mlx.core as mx
from mlx_lm import load

from examples.bench_adaptive import compare, workloads
from fluxinfer.long_context import prompts
from fluxinfer.scheduling import AdaptiveScheduler


def policies(latency=False, stalls=False):
    if stalls:
        return {name: dict(scheduler=AdaptiveScheduler(stall_aware=enabled, individual_stalls=False), chunked_prefill=True)
                for name, enabled in (("latency_aware", False), ("stall_aware", True))}
    if latency:
        return {name: dict(scheduler=AdaptiveScheduler(latency_aware=enabled, stall_aware=False), chunked_prefill=True)
                for name, enabled in (("replay_aware", False), ("latency_aware", True))}
    return {name: dict(scheduler=AdaptiveScheduler(replay_aware=enabled, latency_aware=False), chunked_prefill=True)
            for name, enabled in (("previous", False), ("replay_aware", True))}


def fresh_questions(tokenizer, name):
    questions = [
        "What is 9 minus 7? Reply with one digit.", "Name a mammal.",
        "What does USB stand for?", "Translate goodbye into Spanish.",
        "Answer yes or no. Does ice melt?", "Give the first 15 square numbers.",
        "What is the capital of Japan?", "List the months in order.",
        "What is 7 times 9?", "Write one line of Python to print 17.",
        "Explain how a battery works.", "Complete the phrase: Once upon a",
    ]
    if name == "held_out":
        questions = [
            "What is the opposite of north?", "Write a four-line poem about tea.",
            "Spell the number 18.", "How many hours are in two days?",
            "Give a recipe for lemonade.", "What is the chemical symbol for gold?",
            "Name two European rivers.", "List five types of trees.",
            "Explain why ice floats.", "Show a short Python loop that counts to five.",
            "What is the largest planet?", "Name the days of the week.",
        ]
    inputs = [tokenizer.encode(tokenizer.apply_chat_template(
        [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True),
        add_special_tokens=False) for q in questions]
    return name, 512, 4, inputs, [32]*len(inputs)


def tail_cases(tokenizer):
    """Stress p95 with a long private suffix on the last of twenty requests."""
    inputs = [p for station in (11, 12) for p in prompts(tokenizer, 512, station)[1][:10]]
    caps = [8, 16, 8, 4, 2, 8, 2, 2, 16, 16, 16, 16, 8, 2, 8, 16, 2, 4, 16, 2]
    yield "equal_documents", 512, 4, inputs, caps
    extended = prompts(tokenizer, 1536, 12)[1][9]
    assert extended[:512] == inputs[-1][:512]
    yield "private_suffix", 512, 4, inputs[:-1] + [extended], caps


def run(model, tokenizer, args):
    if args.tail:
        for case in tail_cases(tokenizer):
            yield compare(model, tokenizer.eos_token_ids, case, args.repeats, modes=policies(stalls=True))
        return
    for case in workloads(tokenizer, args.long, args.short):
        modes = policies(args.latency, args.stalls)
        yield compare(model, tokenizer.eos_token_ids, case, args.repeats, modes=modes)
        if case[0] == "short_answers":
            # The first pass on new inputs is a transfer test. Preserve that
            # cold decision separately from the subsequent learned decisions.
            for name in ("fresh_answers", "held_out"):
                yield compare(model, tokenizer.eos_token_ids, fresh_questions(tokenizer, name),
                              args.repeats, modes=modes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeats", type=int, default=4)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--stalls", action="store_true", help="Compare against the latency-aware policy")
    controls.add_argument("--latency", action="store_true", help="Compare against the replay-only policy")
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--long", action="store_true")
    cases.add_argument("--short", action="store_true")
    cases.add_argument("--tail", action="store_true", help="Compare stall policies on synthetic private prefill")
    args = parser.parse_args()
    if args.tail and args.latency:
        parser.error("--tail compares stall-aware scheduling only")
    if args.repeats < 1:
        parser.error("Use a positive repeat count")
    model, tokenizer = load(args.model)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    print(json.dumps(dict(device=mx.device_info()["device_name"], model=args.model,
                          mlx=version("mlx"), mlx_lm=version("mlx-lm"), precision="fp16",
                          repeats=args.repeats, results=list(run(model, tokenizer, args))), indent=2))
