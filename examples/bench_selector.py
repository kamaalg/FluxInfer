"""Frozen pre-decode strategy selection benchmark on new synthetic inputs."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from random import Random

from examples.bench_adaptive import compare
from examples.bench_holdout import assess
from examples.report_long_first import report
from examples.bench_request_risk import idle_gate
from fluxinfer.scheduling import AdaptiveScheduler

# Domain, width, records per source and caps by source. Mix early, middle
# and late reports, equal caps, two long rows, uneven inputs and short chat.
QUEUES = {
    "orchards": (4, 30, [[96, 12, 20], [8, 16, 10], [28, 8], [12, 6, 18]]),
    "wind_farms": (3, 31, [[18, 14, 24], [28, 16, 10], [12, 32, 8], [104, 8]]),
    "terminals": (4, 34, [[12]*4, [12]*4, [12]*4]),
    "trails": (4, 29, [[10, 12], [72, 8], [24, 14], [6, 80, 16], [10, 14]]),
    "workshops": (3, 32, [[24, 16], [32, 12], [28, 18], [8, 22], [84, 12], [76, 8]]),
    "reservoirs": (4, 30, [[68, 10], [14, 16, 8], [18, 8], [8, 10, 24]]),
    "galleries": (4, 33, [[32, 20, 8], [28, 8, 16], [12, 24, 16], [20, 12], [120]]),
}
CHAT = [
    "What is a lunar month?", "Give an example of a palindrome in Spanish.",
    "Name a natural satellite of Mars.", "Write a Python function to check parity.",
    "What number is twice thirteen?", "Explain a linked list.", "Name two desert animals.",
    "Write a riddle about the sea.", "Which country contains Kyoto?", "Describe dew.",
    "Give one synonym for eager.", "Name a woodwind instrument.",
]


def cases(tokenizer, seed):
    rng = Random(seed)

    def encode(text):
        prompt = tokenizer.apply_chat_template([dict(role="user", content=text)],
                                               tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(prompt, add_special_tokens=False)

    for name, (width, count, groups) in QUEUES.items():
        inputs, caps = [], []
        for group in groups:
            doc = f"Inspection series for {name.replace('_', ' ')}, site {rng.randrange(100000)}.\n"
            doc += "".join(f"Entry {i}: rating {rng.randint(10,99)} points, cost {rng.randint(101,999)} credits.\n"
                           for i in range(count))
            for j, cap in enumerate(group):
                note = ""
                if name == "reservoirs" and j == 1:
                    note = "".join(f"Inspector {i} revised the rating to {rng.randint(10,99)}.\n"
                                   for i in range(42))
                task = ("Compare the ratings and costs in a report with detailed recommendations."
                        if cap >= 64 else ["Which rating is highest?", "Give the final cost.",
                                           "Show the lowest cost.", "Give the first rating."][j])
                inputs.append(encode(doc + note + task))
                caps.append(cap)
        yield name, 512, width, inputs, caps
    messages = CHAT.copy()
    rng.shuffle(messages)
    yield "conversation", 512, 4, list(map(encode, messages)), [30]*len(messages)


def evaluate(data):
    summary = assess(data)
    stats = report(data)
    summary["within_previous_peak"] = summary.pop("within_compact_peak")
    summary["within_compact_peak"] = stats["adaptive"]["peak_bytes"] <= stats["compact"]["peak_bytes"]
    rows = []
    for r in data["results"]:
        d = r["samples"]["adaptive"][0]["decision"]
        t = r["median_seconds"]
        fastest = min(("fixed", "continuous", "chunked"), key=t.get)
        # The unchanged adaptive policy runs as a control even on fallbacks.
        rows.append(dict(name=r["name"], selected=d["selected_policy"], predicted=d["predicts_win"],
                         override=d["latency_override"], fastest_static=fastest,
                         observed=t["previous"] < t[fastest],
                         adaptive_gain_ms=1000*(t[fastest]-t["previous"]),
                         selected_gain_ms=1000*(t[fastest]-t["adaptive"])))
    summary["predictions"] = rows
    summary["correct_predictions"] = sum(r["observed"] == r["predicted"] for r in rows)
    return summary


def main(*, extra_modes=None, summary_fn=evaluate):
    import mlx.core as mx
    from mlx_lm import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=310719)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--wait-for")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one repeat")
    model, tokenizer = load(args.model)
    if any(hasattr(layer, "bits") for layer in model.modules()):
        parser.error("Use unquantized weights")
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    modes = dict(fixed={}, continuous=dict(continuous=True),
                 chunked=dict(continuous=True, chunked_prefill=True),
                 compact=dict(scheduler=AdaptiveScheduler(early_wave=False), chunked_prefill=True),
                 previous=dict(scheduler=AdaptiveScheduler(), chunked_prefill=True),
                 adaptive=dict(scheduler=AdaptiveScheduler(predict_static=True), chunked_prefill=True))
    if extra_modes is not None:
        modes = extra_modes
    data = dict(architecture=model.args.model_type, ablation=extra_modes is not None,
                device=mx.device_info()["device_name"], model=Path(args.model).resolve().name,
                hidden_size=model.args.hidden_size, precision="fp16", mlx=version("mlx"),
                mlx_lm=version("mlx-lm"), seed=args.seed, repeats=args.repeats,
                contention_check=bool(args.wait_for), results=[])
    partial = args.output.with_suffix(".partial")
    for case in cases(tokenizer, args.seed):
        row = compare(model, tokenizer.eos_token_ids, case, args.repeats, modes=modes,
                      fresh_scheduler=True, wait_for_idle=idle_gate(args.wait_for))
        row["prompt_lengths"] = list(map(len, case[3]))
        row["input_sha256"] = sha256(json.dumps(case[3]).encode()).hexdigest()
        data["results"].append(row)
        partial.write_text(json.dumps(data, indent=2))
    data["summary"] = summary_fn(data)
    partial.write_text(json.dumps(data, indent=2) + "\n")
    partial.replace(args.output)
    print(data["summary"])


if __name__ == "__main__":
    main()
