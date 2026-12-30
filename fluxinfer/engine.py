"""Greedy decoding with one target model and optional prompt lookup."""
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache, can_trim_prompt_cache, trim_prompt_cache

from .policy import Controller, PromptIndex


def verify(proposal, predictions):
    """Accept the longest matching prefix, then emit one target prediction."""
    if len(predictions) != len(proposal) + 1:
        raise ValueError("Need one more prediction than proposed tokens")
    accepted = 0
    for draft, target in zip(proposal, predictions):
        if draft != target:
            break
        accepted += 1
    return predictions[:accepted + 1], len(proposal) - accepted


def decode(model, prompt, max_tokens, eos_ids=(), mode="adaptive", depth=8):
    if not prompt or max_tokens < 1 or depth < 1:
        raise ValueError("Need a prompt and positive token and draft limits")
    if mode not in ("greedy", "fixed", "adaptive"):
        raise ValueError("Unknown decoding mode")
    cache = make_prompt_cache(model)
    if mode != "greedy" and not can_trim_prompt_cache(cache):
        raise ValueError("Speculation requires a trimmable KV cache")
    index = None if mode == "greedy" else PromptIndex(prompt)
    controller = Controller(depth) if mode == "adaptive" else None
    output, trace = [], []
    # Prefill emits the first token. After every round the cache holds
    # exactly the committed sequence except for its last token.
    for start in range(0, len(prompt)-1, 512):
        chunk = prompt[start:min(start+512, len(prompt)-1)]
        model(mx.array([chunk]), cache=cache)
        mx.eval([layer.state for layer in cache])
    first = model(mx.array([[prompt[-1]]]), cache=cache)
    output.append(mx.argmax(first[0, -1]).item())
    if index:
        index.extend(output)
    while len(output) < max_tokens and output[-1] not in eos_ids:
        start = perf_counter_ns()
        limit = min(controller.depth() if controller else depth, max_tokens-len(output)-1)
        proposal = index.propose(limit) if index else []
        logits = model(mx.array([[output[-1], *proposal]]), cache=cache)
        predictions = mx.argmax(logits[0], axis=-1).tolist()
        committed, rejected = verify(proposal, predictions)
        # Stop at the first EOS even if it appeared inside the matched prefix.
        for i, token in enumerate(committed):
            if token in eos_ids:
                committed = committed[:i+1]
                break
        rollback = len(predictions) - len(committed)
        if rollback and trim_prompt_cache(cache, rollback) != rollback:
            raise RuntimeError("KV rollback failed")
        output.extend(committed)
        if index:
            index.extend(committed)
        elapsed = perf_counter_ns() - start
        accepted = min(len(proposal)-rejected, len(committed))
        if controller and output[-1] not in eos_ids:
            controller.observe(len(proposal), accepted, elapsed)
        trace.append(dict(drafted=len(proposal), accepted=accepted, rollback=rollback,
                          committed=len(committed), elapsed_ns=elapsed))
    return output, trace
