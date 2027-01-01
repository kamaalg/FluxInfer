"""Cold scheduler comparison on new synthetic prompts. No per-case tuning."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from random import Random
from statistics import median

import mlx.core as mx
from mlx_lm import load

from examples.bench_adaptive import compare


def workloads(tokenizer, seed):
    rng = Random(seed)

    def encode(text):
        template = tokenizer.apply_chat_template([dict(role="user", content=text)],
                                                 tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(template, add_special_tokens=False)

    questions = ["List the highest and lowest readings and explain how you found them.",
                 "Convert the first five records to JSON.", "Write Python to parse this data.",
                 "Give a short summary of the trend.", "Suggest three checks for anomalies.",
                 "Return a table of hourly changes.", "Calculate a rolling mean in SQL."]
    # Balanced, uneven and reversed demand. Keep the same caps when changing the seed.
    for name, width, limits in [
        ("uniform", 4, [[10]*4]*3),
        ("late_report", 4, [[8, 16, 8], [12, 8, 24], [16, 8, 12], [96]]),
        ("early_report", 4, [[96], [8, 16, 8], [12, 8, 24], [16, 8, 12]]),
        ("uneven", 6, [[12, 8, 24, 8], [48, 8], [12, 32, 12], [64, 16], [8, 16, 80]]),
        ("private_notes", 4, [[8, 8, 24], [32, 16, 8, 12], [16, 48], [64, 8, 8]]),
    ]:
        inputs, caps = [], []
        for doc, group in enumerate(limits):
            log = f"Sensor {rng.randrange(10**8)}. Hourly tank levels in litres.\n"
            log += "".join(f"Hour {h}: {rng.randrange(100, 999)}\n" for h in range(64))
            for j, cap in enumerate(group):
                notes = ""
                if name == "private_notes" and j == 1:
                    notes = "\nMaintenance history.\n" + "".join(
                        f"Visit {i}, valve {rng.randrange(100)} replaced.\n" for i in range(60))
                inputs.append(encode(log + notes + rng.choice(questions) + f" Use format {j+1}."))
                caps.append(cap)
        yield name, 512, width, inputs, caps

    chat = ["Name the largest ocean.", "How many sides has a hexagon?", "Write a limerick about toast.",
            "Convert 30 minutes to seconds.", "What is the plural of goose?", "Explain a Python tuple.",
            "Translate sunflower into Italian.", "List three brass instruments.", "What is 11 times 12?",
            "Finish this line of code: for idx in", "Give a fruit starting with P.", "Describe fog."]
    rng.shuffle(chat)
    yield "chat", 512, 4, list(map(encode, chat)), [32]*len(chat)


def summary(results):
    totals = {mode: sum(r["median_seconds"][mode] for r in results)
              for mode in results[0]["samples"]}
    best = min((m for m in totals if m != "adaptive"), key=totals.get)
    waves = [wave for r in results for t in r["samples"]["adaptive"]
             for wave in t["prefill_stalls"]]
    errors = sorted(abs(w["actual_ms"]-w["predicted_ms"]) for w in waves)
    return dict(total_seconds=totals, best_static=best,
                savings_pct=100*(1-totals["adaptive"]/totals[best]),
                timed_tokens=sum(sum(r["output_lengths"])*sum(map(len, r["samples"].values()))
                                 for r in results),
                admissions=len(waves), median_absolute_error_ms=median(errors),
                weighted_absolute_error=sum(errors)/sum(w["actual_ms"] for w in waves))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=49361)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one repeat")
    digest = sha256()
    for filename in ("fluxinfer/scheduling.py", "fluxinfer/batched.py", "fluxinfer/prefix.py"):
        digest.update((Path(__file__).resolve().parents[1] / filename).read_bytes())
    model, tokenizer = load(args.model)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    results = [compare(model, tokenizer.eos_token_ids, case, args.repeats, fresh_scheduler=True)
               for case in workloads(tokenizer, args.seed)]
    print(json.dumps(dict(device=mx.device_info()["device_name"], model=args.model,
                          mlx=version("mlx"), mlx_lm=version("mlx-lm"), precision="fp16",
                          repeats=args.repeats, seed=args.seed, policy_sha256=digest.hexdigest(),
                          summary=summary(results), results=results), indent=2))
