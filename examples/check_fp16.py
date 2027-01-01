"""Isolate batch width, left padding and prefix reuse on the five Metal regressions."""
import argparse
from importlib.metadata import version
import json

import mlx.core as mx
from mlx_lm import load

from fluxinfer.batched import _merge, prepare
from fluxinfer.long_context import prompts
from fluxinfer.prefix import BLOCK, PrefixPool
from fluxinfer.queue import native


def predict(model, forks, prompt, count):
    layers = _merge(forks)
    x = mx.array([[prompt[-1]]] * len(forks))
    predictions = []
    for _ in range(count):
        x = mx.argmax(model(x, cache=layers)[:, -1, :], axis=-1)[:, None]
        mx.async_eval(x)
        predictions.append(x[0, 0])
    return mx.stack(predictions).tolist()


def check(model, tokenizer, prefix, request, position, refill_pad):
    prompt = prompts(tokenizer, prefix, request % 4 + 1)[1][request // 4]
    expected = native(model, prompt, None, position + 1, tokenizer.eos_token_ids)
    pool = PrefixPool(model, prefix, 120 * 2**20)
    pool.acquire(prompt)
    hit = prepare(pool, [prompt])[0]
    bypass = PrefixPool(model, prefix + BLOCK, 1)
    fresh = prepare(bypass, [prompt])[0]
    if bypass.misses or pool.hits != 1:
        raise RuntimeError("Expected one cache hit and one bypass")
    for a, b in zip(hit, fresh, strict=True):
        if a.offset != b.offset or not all(
            mx.array_equal(x, y).item()
            for x, y in zip(a.keys_and_values(), b.keys_and_values(), strict=True)
        ):
            raise RuntimeError("Prefix reuse changed prefill KV state")

    # Hold the observed row fixed. A longer companion forces left padding
    # without changing the observed row's prompt or its logical positions.
    trials = []
    shapes = [(2, 0), (6, 0), (6, 1), (6, 2), (6, 3), (6, 8)]
    if refill_pad:
        shapes.append((6, refill_pad))
    for width, pad in shapes:
        other = prepare(pool, [prompt[:-1] + [1]*pad + prompt[-1:]])[0] if pad else hit
        ids = predict(model, [hit]*(width - 1) + [other], prompt, position + 1)
        trials.append(dict(width=width, padding=pad, same_history=ids[:-1] == expected[:-1],
                           selected=ids[-1]))
    # Single-row decoding mutates the supplied cache, so run it last.
    if predict(model, [hit], prompt, position + 1) != expected:
        raise RuntimeError("Single-row decoding changed the serial result")
    return dict(prefix=prefix, request=request, position=position, serial=expected[-1],
                prefill_match=True, trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    model, tokenizer = load(args.model)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    # (prefix, request, token index, padding). The last value includes
    # decode steps already taken by the longest survivor at admission.
    cases = [(512, 17, 3, 21), (512, 22, 1, 14), (1536, 2, 0, 95),
             (1536, 39, 19, 64), (1536, 47, 29, 0)]
    print(json.dumps(dict(device=mx.device_info()["device_name"], model=args.model,
                          mlx=version("mlx"), mlx_lm=version("mlx-lm"), precision="fp16",
                          cases=[check(model, tokenizer, *case) for case in cases]), indent=2))
