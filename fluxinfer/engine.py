"""Greedy decoding with prompt lookup and an optional neural drafter."""
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache, can_trim_prompt_cache, trim_prompt_cache

from .draft import Drafter
from .policy import Controller, NeuralPolicy, PromptIndex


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


def decode(model, prompt, max_tokens, eos_ids=(), mode="adaptive", depth=8, draft_model=None):
    if not prompt or max_tokens < 1 or depth < 1:
        raise ValueError("Need a prompt and positive token and draft limits")
    if mode not in ("greedy", "fixed", "adaptive", "neural", "hybrid"):
        raise ValueError("Unknown decoding mode")
    use_draft = mode in ("neural", "hybrid")
    if use_draft and draft_model is None:
        raise ValueError("This mode requires a draft model")
    drafter = Drafter(draft_model) if use_draft else None
    neural = NeuralPolicy(depth) if mode == "hybrid" else None
    cache = make_prompt_cache(model)
    if mode != "greedy" and not can_trim_prompt_cache(cache):
        raise ValueError("Speculation requires a trimmable KV cache")
    index = PromptIndex(prompt) if mode in ("fixed", "adaptive", "hybrid") else None
    history = index.history if index else list(prompt)
    controller = Controller(depth) if mode in ("adaptive", "hybrid") else None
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
    else:
        history.extend(output)
    while len(output) < max_tokens and output[-1] not in eos_ids:
        start = perf_counter_ns()
        remaining = max_tokens - len(output) - 1
        limit = min(controller.depth() if controller else depth, remaining)
        proposal = index.propose(limit) if index else []
        source = "lookup" if proposal else "greedy"
        catch_up = 0
        if drafter and not proposal and remaining:
            count = min(neural.depth() if neural else depth, remaining)
            if count:
                source = "neural"
                catch_up = len(history) - drafter.position
                proposal = drafter.propose(history, count)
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
        else:
            history.extend(committed)
        draft_rollback = drafter.reconcile(len(history)) if source == "neural" else 0
        elapsed = perf_counter_ns() - start
        accepted = min(len(proposal)-rejected, len(committed))
        if output[-1] not in eos_ids:
            if controller and source != "neural":
                controller.observe(len(proposal), accepted, elapsed)
            if neural and source != "lookup":
                neural.observe(len(proposal), accepted, elapsed)
        trace.append(dict(source=source, draft_rollback=draft_rollback, catch_up=catch_up,
                          drafted=len(proposal), accepted=accepted, rollback=rollback,
                          committed=len(committed), elapsed_ns=elapsed))
    return output, trace
