"""Greedy decoding with prompt lookup and an optional neural drafter."""
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache, can_trim_prompt_cache, trim_prompt_cache

from .draft import Drafter
from .prefix import prefill
from .policy import Controller, CostPolicy, GuardedPolicy, NeuralPolicy, PromptIndex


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


def replay_suffix(model, cache, output, anchor, width, *, queued=True):
    """Rebuild post-speculation KV entries in single-token order on a near tie."""
    rewind = len(output) - anchor + width
    if trim_prompt_cache(cache, rewind) != rewind:
        raise RuntimeError("Cannot restore sequential cache")
    # The inputs are already known. Keep single-token model calls for
    # numerical parity, but queue them before synchronizing on their IDs.
    chunk = 16 if queued else 1
    for start in range(anchor-1, len(output), chunk):
        pending = []
        for token in output[start:start+chunk]:
            logits = model(mx.array([[token]]), cache=cache)
            best = mx.argmax(logits[0, -1])
            if queued:
                mx.async_eval(best)
            pending.append(best)
        ids = mx.stack(pending).tolist() if queued else [pending[0].item()]
        for pos, prediction in enumerate(ids, start+1):
            if pos < len(output) and prediction != output[pos]:
                raise RuntimeError(f"Earlier speculative decision diverged at {pos}")
    return ids[-1]


def pipelined_tail(model, cache, last, count, eos_ids, *, metrics=None, started=None):
    """Overlap host reads with one pending GPU step during greedy decoding."""
    tokens = []
    x = mx.array([[last]])
    pending = None
    for _ in range(count):
        logits = model(x, cache=cache)
        x = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
        mx.async_eval(x)
        if pending is not None:
            token = pending.item()
            if not tokens and metrics is not None:
                metrics["first_token_ms"] = (perf_counter_ns()-started)/1e6
            tokens.append(token)
            if token in eos_ids:
                # One extra input was submitted before the EOS became visible.
                mx.eval(x)
                if trim_prompt_cache(cache, 1) != 1:
                    raise RuntimeError("Cannot roll back the lookahead step")
                return tokens
        pending = x
    if pending is not None:
        tokens.append(pending.item())
        if len(tokens) == 1 and metrics is not None:
            metrics["first_token_ms"] = (perf_counter_ns()-started)/1e6
    return tokens


def decode(model, prompt, max_tokens, eos_ids=(), mode="adaptive", depth=8, draft_model=None,
           profile=None, *, prefix=None, metrics=None):
    started = perf_counter_ns()
    if not prompt or max_tokens < 1 or depth < 1:
        raise ValueError("Need a prompt and positive token and draft limits")
    if mode not in ("pipeline", "greedy", "fixed", "adaptive", "neural", "hybrid", "calibrated", "guarded"):
        raise ValueError("Unknown decoding mode")
    use_draft = mode in ("neural", "hybrid", "calibrated", "guarded")
    if use_draft and draft_model is None:
        raise ValueError("This mode requires a draft model")
    if mode in ("calibrated", "guarded") and profile is None:
        raise ValueError("Calibrated mode requires a timing profile")
    cost = CostPolicy(profile) if mode == "calibrated" else None
    if mode == "guarded":
        cost = GuardedPolicy(profile)
    drafter = Drafter(draft_model) if use_draft else None
    neural = NeuralPolicy(depth) if mode == "hybrid" else None
    if prefix is None:
        cache, reused = make_prompt_cache(model), 0
    else:
        cache, reused = prefix.fork(model, prompt)
    if mode != "greedy" and not can_trim_prompt_cache(cache):
        raise ValueError("Speculation requires a trimmable KV cache")
    index = PromptIndex(prompt) if mode in ("fixed", "adaptive", "hybrid", "calibrated", "guarded") else None
    history = index.history if index else list(prompt)
    controller = Controller(depth) if mode in ("adaptive", "hybrid") else None
    output, trace = [], []
    # Prefill emits the first token. After every round the cache holds
    # exactly the committed sequence except for its last token.
    prefill(model, cache, prompt, reused, len(prompt)-1)
    if mode == "pipeline":
        # Launch the next step before the first host read. No draft model,
        # host-side n-gram index or log-probability tensor is needed here.
        if metrics is not None:
            metrics["reused_tokens"] = reused
        tokens = pipelined_tail(model, cache, prompt[-1], max_tokens, eos_ids,
                                metrics=metrics, started=started)
        return tokens, [dict(source="pipeline", replayed=0, draft_rollback=0,
                             predicted_ns_per_token=None, catch_up=0, drafted=0,
                             accepted=0, rollback=0, committed=len(tokens),
                             elapsed_ns=perf_counter_ns()-started)]
    first = model(mx.array([[prompt[-1]]]), cache=cache)
    output.append(mx.argmax(first[0, -1]).item())
    if metrics is not None:
        metrics.update(reused_tokens=reused, first_token_ms=(perf_counter_ns()-started)/1e6)
    if index:
        index.extend(output)
    else:
        history.extend(output)
    anchor = None
    sequential = False
    while len(output) < max_tokens and output[-1] not in eos_ids:
        start = perf_counter_ns()
        remaining = 0 if sequential else max_tokens - len(output) - 1
        limit = min(controller.depth() if controller else depth, remaining)
        proposal = index.propose(limit) if index else []
        predicted_ns = None
        source = "lookup" if proposal else "greedy"
        catch_up = 0
        if cost:
            predicted_ns, source, count = cost.choose(
                limit, bool(proposal), len(history) - drafter.position)
            proposal = proposal[:count] if source == "lookup" else []
        elif drafter and not proposal and remaining:
            count = min(neural.depth() if neural else depth, remaining)
            if count:
                source = "neural"
        if mode == "guarded" and source == "greedy" and anchor is None:
            # A speculative cache still requires near-tie monitoring. Only
            # pipeline from an entirely sequential or fully replayed prefix.
            tail = pipelined_tail(model, cache, output[-1], max_tokens-len(output), eos_ids)
            output.extend(tail)
            trace.append(dict(source="pipeline", replayed=0, draft_rollback=0,
                              predicted_ns_per_token=predicted_ns, catch_up=0,
                              drafted=0, accepted=0, rollback=0, committed=len(tail),
                              elapsed_ns=perf_counter_ns()-start))
            break
        if source == "neural":
            catch_up = len(history) - drafter.position
            proposal = drafter.propose(history, count)
        if proposal and anchor is None:
            anchor = len(output)
        logits = model(mx.array([[output[-1], *proposal]]), cache=cache)[0]
        best = mx.argmax(logits, axis=-1)
        if anchor is not None:
            # Batch shape can change low-precision reductions and tie-breaking.
            # Two representable increments at logit magnitude 16.
            margin = 0.03125 if logits.dtype == mx.float16 else 0.25
            near = mx.sum(logits >= mx.max(logits, axis=-1, keepdims=True) - margin,
                          axis=-1) > 1
            mx.eval(best, near)
        predictions = best.tolist()
        committed, rejected = verify(proposal, predictions)
        # Stop at the first EOS even if it appeared inside the matched prefix.
        for i, token in enumerate(committed):
            if token in eos_ids:
                committed = committed[:i+1]
                break
        replayed = 0
        if anchor is not None and any(near.tolist()[:len(committed)]):
            committed = [replay_suffix(model, cache, output, anchor, len(predictions),
                                       queued=mode != "calibrated")]
            replayed = len(output) - anchor + 1
            anchor = None
            sequential = True
            rejected = len(proposal)
        rollback = len(predictions) - len(committed)
        if not replayed and rollback and trim_prompt_cache(cache, rollback) != rollback:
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
            if cost:
                cost.observe(source, len(proposal), accepted)
            if controller and source != "neural":
                controller.observe(len(proposal), accepted, elapsed)
            if neural and source != "lookup":
                neural.observe(len(proposal), accepted, elapsed)
        trace.append(dict(source=source, replayed=replayed, predicted_ns_per_token=predicted_ns,
                          draft_rollback=draft_rollback, catch_up=catch_up,
                          drafted=len(proposal), accepted=accepted, rollback=rollback,
                          committed=len(committed), elapsed_ns=elapsed))
    return output, trace
