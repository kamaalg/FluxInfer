"""Run a small offline queue with the opt-in static selector."""
import argparse

import mlx.core as mx
from mlx_lm import load

from fluxinfer.batched import decode_many
from fluxinfer.prefix import PrefixPool
from fluxinfer.scheduling import AdaptiveScheduler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    model, tokenizer = load(args.model)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    questions = [
        "Name the capital of Japan.",
        "Explain why leaves change color.",
        "What is 9 times 7?",
        "Write a Python function that reverses a list.",
        "Name three planets.",
        "Give an example of a renewable energy source.",
    ]
    inputs = []
    for question in questions:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
        )
        inputs.append(tokenizer.encode(text, add_special_tokens=False))
    pool = PrefixPool(model, length=512, max_bytes=40 * 2**20)
    metrics = {}
    outputs = decode_many(
        pool, inputs, [12, 48, 8, 64, 16, 24], tokenizer.eos_token_ids, max_batch=4,
        scheduler=AdaptiveScheduler(predict_static=True), chunked_prefill=True, metrics=metrics,
    )
    print("Selected policy", metrics["decision"]["selected_policy"])
    for question, ids in zip(questions, outputs, strict=True):
        print(f"\n{question}\n{tokenizer.decode(ids, skip_special_tokens=True)}")


if __name__ == "__main__":
    main()
