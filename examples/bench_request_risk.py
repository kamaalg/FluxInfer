"""Cold-start comparison for replay risk and EOS predictions."""
import argparse
from importlib.metadata import version
import subprocess
import time
import json

import mlx.core as mx
from mlx_lm import load

from examples.bench_adaptive import compare
from examples.bench_unseen import workloads
from fluxinfer.scheduling import AdaptiveScheduler


def cases(tokenizer, seed, extended):
    for case in workloads(tokenizer, seed):
        yield case
        if extended and case[0] == "early_report":
            _, prefix, width, prompts, caps = case
            yield "extended_report", prefix, width, prompts, [128] + caps[1:]
    questions = [
        "Name a country bordering Portugal.", "Give the first ten Fibonacci numbers.",
        "Explain why tides occur.", "What's the square root of 81?",
        "Translate thank you into Dutch.", "List four colors of the rainbow.",
        "Describe a solar eclipse in detail.", "Write an example of a SQL join.",
        "What is a palindrome?", "Spell twelve in French.", "Suggest three hiking snacks.",
        "How many minutes in a day?", "Write two lines of dialogue between astronauts.",
        "Who wrote Hamlet?", "What language is spoken in Brazil?", "Give me a Python class for a cat."
    ]
    if extended:
        questions = [
            "Explain a total lunar eclipse.", "What is 8 cubed?", "Write a haiku about a train.",
            "What is the antonym of empty?", "Give two examples of metaphors.", "Translate moon into Polish.",
            "Which planet has the shortest year?", "How is bread made?", "Convert 2 km to metres.",
            "Write a function in Go that adds two integers.", "Name three freshwater fish.",
            "What does HTML stand for?", "List the first five even numbers.", "What is a compound sentence?",
            "Show a JSON example of a recipe.", "How many months are in a quarter?"
        ]
    inputs = [tokenizer.encode(tokenizer.apply_chat_template(
        [dict(role="user", content=q)], tokenize=False, add_generation_prompt=True),
        add_special_tokens=False) for q in questions]
    yield "new_chat", 512, 4, inputs, [48]*len(inputs)


def idle_gate(pattern):
    """Wait for a known competing job to exit, without changing other processes."""
    if not pattern:
        return None

    def wait():
        overlap = False
        while True:
            status = subprocess.run(["pgrep", "-f", pattern], stdout=subprocess.DEVNULL)
            if status.returncode == 1:
                return overlap
            status.check_returncode()
            overlap = True
            time.sleep(2)
    return wait


def run(model, tokenizer, args):
    for case in cases(tokenizer, args.seed, args.extended):
        previous = AdaptiveScheduler(request_aware=args.long_first or args.compact or args.early_wave,
                                     long_first=args.compact or args.early_wave,
                                     compact=args.early_wave, early_wave=False)
        adaptive = AdaptiveScheduler(risk_margin=args.risk_margin,
                                     long_first=args.long_first or args.compact or args.early_wave,
                                     compact=args.compact or args.early_wave, early_wave=args.early_wave)
        modes = dict(fixed={}, continuous=dict(continuous=True),
                     chunked=dict(continuous=True, chunked_prefill=True),
                     previous=dict(scheduler=previous, chunked_prefill=True),
                     adaptive=dict(scheduler=adaptive, chunked_prefill=True))
        yield compare(model, tokenizer.eos_token_ids, case, args.repeats,
                      modes=modes, fresh_scheduler=True, wait_for_idle=idle_gate(args.wait_for))



def summarize(results):
    totals = {key: sum(r["median_seconds"][key] for r in results) for key in results[0]["samples"]}
    best = min(("fixed", "continuous", "chunked"), key=totals.get)
    return dict(total_seconds=totals, best_static=best,
                savings_vs_static_pct=100*(1-totals["adaptive"]/totals[best]),
                savings_vs_previous_pct=100*(1-totals["adaptive"]/totals["previous"]),
                timed_tokens=sum(sum(r["output_lengths"])*sum(map(len, r["samples"].values()))
                                 for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=71923)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--risk-margin", type=float, default=1.0)
    parser.add_argument("--extended", action="store_true", help="Add a 128-token report and use new chats")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--early-wave", action="store_true",
                        help="Compare priority starts against compact checkpoints")
    policy.add_argument("--compact", action="store_true",
                        help="Compare handoff-only checkpoints against full-width checkpoints")
    policy.add_argument("--long-first", action="store_true",
                        help="Compare initial serial admission with the previous request-aware policy")
    parser.add_argument("--wait-for", help="pgrep pattern for competing jobs to wait for outside timers")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one repeat")
    model, tokenizer = load(args.model)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    results = list(run(model, tokenizer, args))
    print(json.dumps(dict(device=mx.device_info()["device_name"], model=args.model,
                          mlx=version("mlx"), mlx_lm=version("mlx-lm"), precision="fp16",
                          repeats=args.repeats, seed=args.seed, extended=args.extended,
                          contention_check=bool(args.wait_for), early_wave=args.early_wave,
                          compact=args.compact, long_first=args.long_first, risk_margin=args.risk_margin, summary=summarize(results),
                          results=results), indent=2))
