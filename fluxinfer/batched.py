"""Greedy microbatches and continuous decoding for offline request queues."""
from itertools import islice
from math import ceil
from statistics import median
from time import perf_counter_ns

from .prefix import finish, prefill_steps


def batches(pool, prompts, max_batch, *, pad=False):
    """Group by resident prefix, then optionally by exact length, retaining original indices."""
    if max_batch < 1:
        raise ValueError("Batch size must be positive")
    for group in pool.groups(prompts):
        if pad:
            buckets = [group]
        else:
            lengths = {}
            for i in group:
                lengths.setdefault(len(prompts[i]), []).append(i)
            buckets = lengths.values()
        for bucket in buckets:
            for start in range(0, len(bucket), max_batch):
                yield bucket[start:start+max_batch]


def token_limits(limit, count):
    """Normalize a shared cap or one output cap per request in submission order."""
    if isinstance(limit, int):
        if type(limit) is int and limit > 0:
            return [limit] * count
        raise ValueError("Use a positive token limit")
    try:
        limits = list(limit)
    except TypeError as exc:
        raise ValueError("Provide an integer or one limit per request") from exc
    if len(limits) != count or any(type(n) is not int or n < 1 for n in limits):
        raise ValueError("Use one positive token limit per request")
    return limits


def prepare(pool, prompts):
    """Preserve single-request prefill shapes to minimize FP16 rounding changes."""
    if not prompts or any(not p for p in prompts):
        raise ValueError("Use nonempty prompts")
    return [finish(_prepare_steps(pool, prompt)) for prompt in prompts]


def _prepare_steps(pool, prompt, *, refresh=True):
    from mlx_lm.models.cache import KVCache, make_prompt_cache

    snapshot = yield from pool.acquire_steps(prompt, refresh=refresh)
    layers, start = (snapshot.fork(pool.model, prompt) if snapshot else
                     (make_prompt_cache(pool.model), 0))
    if not layers or any(type(layer) is not KVCache for layer in layers):
        raise ValueError("Batching requires standard KVCache layers")
    yield from prefill_steps(pool.model, layers, prompt, start, len(prompt)-1)
    return layers


class _Staged:
    """At most one waiting request owns a partially prepared cache."""
    def __init__(self, pool, prompt, metrics):
        self.steps = _prepare_steps(pool, prompt)
        key = pool.key(prompt)
        self.cold = pool.length if key is not None and not pool.resident(key) else 0
        self.tokens = 0
        self.layers = None
        self.metrics = metrics

    def advance(self):
        if self.layers is not None:
            return
        start = perf_counter_ns()
        try:
            n = next(self.steps)
        except StopIteration as done:
            self.layers = done.value
        else:
            self.tokens += n
            if self.metrics is not None:
                self.metrics["staged_chunks"] += 1
                self.metrics["staged_tokens"] += n
        if self.metrics is not None:
            self.metrics["staged_ms"] += (perf_counter_ns() - start) / 1e6

    def take(self):
        return self.layers if self.layers is not None else finish(self.steps)


class _Timing:
    """Host observation times for offline predictions, before any corrective replay."""
    def __init__(self, count):
        self.start = perf_counter_ns()
        self.first = [None] * count
        self.last = [None] * count
        self.max_gap = 0
        self.forecaster = None
        self.stalls = []
        self.prefill_ms = 0
        self.decode_ms = 0
        self.fp16_checked = False
        self.checks = [[0, 0] for _ in range(count)]

    def forecast(self, pool, incoming, indices, staged=None):
        if self.forecaster is not None and incoming:
            cold = min(staged.cold, staged.tokens) if staged else 0
            private = staged.tokens - cold if staged else 0
            row = self.forecaster.forecast_stall(pool, incoming, cold, private)
            self.stalls.append(dict(row, indices=list(indices), staged_tokens=cold+private))

    def prefilled(self, elapsed):
        self.prefill_ms += elapsed
        if self.forecaster is not None:
            row = self.stalls[-1]
            row["actual_ms"] = elapsed
            self.forecaster.observe_stall(row, elapsed)

    def token(self, index, now):
        if self.last[index] is None:
            self.first[index] = (now - self.start) / 1e6
        else:
            self.max_gap = max(self.max_gap, (now - self.last[index]) / 1e6)
        self.last[index] = now


def _merge_padded(forks, lengths, reserve=None):
    """Pack live histories directly into the first decode allocation."""
    import mlx.core as mx
    from mlx_lm.models.cache import BatchKVCache

    end = max(lengths)
    longest = lengths.index(end)
    padding = [end - n for n in lengths]
    offsets = mx.array(lengths)
    layers = []
    for parts in zip(*forks, strict=True):
        layer = BatchKVCache(padding)
        # BatchKVCache.merge allocates exactly end positions, so its first
        # append immediately copies the whole batch into a larger buffer.
        sample = parts[longest]
        # The short-output policy only needs spare positions up to the
        # decode cap. Longer histories can still grow via update_and_fetch.
        spare = layer.step if reserve is None else min(layer.step, reserve)
        shape = (len(parts), sample.keys.shape[1], end + spare)
        keys = mx.zeros((*shape, sample.keys.shape[3]), dtype=sample.keys.dtype)
        values = mx.zeros((*shape, sample.values.shape[3]), dtype=sample.values.dtype)
        for row, (part, start) in enumerate(zip(parts, padding, strict=True)):
            if start < end:
                keys[row:row+1, :, start:end] = part.keys[:, :, :part.offset]
                values[row:row+1, :, start:end] = part.values[:, :, :part.offset]
        layer.state = (keys, values, offsets, layer.left_padding, end)
        layers.append(layer)
    return layers


def _merge(forks, reserve=None):
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    if len(forks) == 1:
        return forks[0]
    lengths = [group[0].offset for group in forks]
    if len(set(lengths)) > 1:
        # MLX masks the left padding and tracks each row's own RoPE position.
        return _merge_padded(forks, lengths, reserve)
    layers = []
    for parts in zip(*forks, strict=True):
        layer = KVCache()
        offset = parts[0].offset
        if offset:
            # Individual requests can have different amounts of allocated slack.
            layer.state = (mx.concatenate([p.keys[:, :, :offset] for p in parts]),
                           mx.concatenate([p.values[:, :, :offset] for p in parts]), offset)
        layers.append(layer)
    return layers


def _survivor(layers, row, length):
    """View just the live suffix of a left-padded row, excluding allocation slack."""
    from mlx_lm.models.cache import KVCache

    # Both cache types expose the physical end via size(). The host knows
    # each logical length, so extracting rows needs no per-layer GPU read.
    fork = []
    for layer in layers:
        end = layer.size()
        part = KVCache()
        part.state = (layer.keys[row:row+1, :, end-length:end, :],
                      layer.values[row:row+1, :, end-length:end, :], length)
        fork.append(part)
    return fork


def _generate(model, layers, last, outputs, limits, eos, *, continuous, probes=None, checks=None,
              timing=None, indices=None, staged=None):
    """Run until the first completion (continuous) or the last (fixed)."""
    import mlx.core as mx

    remaining = [n - len(seq) for n, seq in zip(limits, outputs, strict=True)]
    steps = min(remaining) if continuous else max(remaining)
    x = mx.array([[token] for token in last])
    # A lone survivor may still carry KV entries from a wider batch.
    check_scores = checks is not None and (len(outputs) > 1 or bool(outputs[0]))
    # Only untimed diagnostic replays request scores. The host's output list
    # trails submitted steps by one, so compute positions before lookahead.
    watch = {}
    if probes:
        for row, probe in enumerate(probes):
            if probe is not None:
                step = probe.position - len(outputs[row])
                if 0 <= step < remaining[row]:
                    watch.setdefault(step, []).append((row, probe))

    def collect(prediction):
        ids, near = prediction
        flags = near.tolist() if near is not None else None
        finished = 0
        tokens = ids.tolist()
        now = perf_counter_ns() if timing else None
        for row, (seq, cap, token) in enumerate(zip(outputs, limits, tokens, strict=True)):
            if len(seq) < cap and (not seq or seq[-1] not in eos):
                seq.append(token)
                if timing:
                    timing.token(indices[row], now)
                if timing and flags is not None:
                    sample = timing.checks[indices[row]]
                    sample[0] += 1
                    sample[1] += int(flags[row])
                if flags is not None and flags[row]:
                    checks[row] = len(seq)
            if len(seq) == cap or seq[-1] in eos:
                finished += 1
        return finished > 0 if continuous else finished == len(outputs)

    pending = None
    for step in range(steps):
        logits = model(x, cache=layers)[:, -1, :]
        x = mx.argmax(logits, axis=-1)
        for row, probe in watch.get(step, ()):
            probe.scores = logits[row]
        near = None
        if check_scores and logits.dtype == mx.float16:
            if timing:
                timing.fp16_checked = True
            # Include ties and two FP16 increments near a logit of 16.
            threshold = mx.max(logits, axis=-1, keepdims=True) - 0.03125
            near = mx.sum(logits >= threshold, axis=-1) > 1
            mx.async_eval(x, near)
        else:
            mx.async_eval(x)
        del logits
        if pending is not None and collect(pending):
            # EOS was observed one step late. Commit the lookahead only for
            # survivors so their KV offsets still trail the output by one.
            if continuous:
                collect((x, near))
            else:
                mx.eval(x)
            return step + 1
        if staged is not None and pending is not None and step + 1 < steps:
            staged.advance()
        pending = x, near
        x = x[:, None]
    collect(pending)
    return steps


def _prompt_view(layers, row, start, length):
    """Slice only the original serial prefill. First append allocates private storage."""
    from mlx_lm.models.cache import KVCache

    cache = []
    for layer in layers:
        part = KVCache()
        if length:
            end = start + length
            part.state = (layer.keys[row:row+1, :, start:end, :],
                          layer.values[row:row+1, :, start:end, :], length)
        cache.append(part)
    return cache


def _replay(pool, prompts, outputs, limits, eos, checks, metrics, *, refresh=True, saved=None,
            live=None):
    """Verify through the last close decision, keeping a matching batch suffix."""
    from .engine import pipelined_tail
    from .replay import verify_prefix

    started = perf_counter_ns()
    tokens = corrections = discarded = 0
    for i, count in checks.items():
        prompt = prompts[i]
        checkpoint = saved.pop(i, None) if saved else None
        if checkpoint is None and live is not None:
            packed, origins = live
            row, offset = origins[i]
            layers = _prompt_view(packed, row, offset, len(prompt)-1)
            start = 0
            metrics["live_replays"] += 1
            metrics["live_prompt_tokens"] += len(prompt)-1
        elif checkpoint is None:
            layers = finish(_prepare_steps(pool, prompt, refresh=refresh))
            start = 0
        else:
            layers, start = checkpoint
            metrics["checkpoint_hits"] += 1
        candidate = outputs[i][start:count]
        last = outputs[i][start-1] if start else prompt[-1]
        verified, dropped = verify_prefix(pool.model, layers, last, candidate, eos)
        discarded += dropped
        tokens += len(verified)
        if verified != candidate:
            corrections += 1
            verified = outputs[i][:start] + verified
            if verified[-1] not in eos and len(verified) < limits[i]:
                tail = pipelined_tail(pool.model, layers, verified[-1], limits[i] - len(verified), eos)
                tokens += len(tail)
                verified.extend(tail)
            outputs[i] = verified
        del layers
    if metrics is not None:
        for key, n in (("replayed_requests", len(checks)), ("replayed_tokens", tokens),
                       ("corrected_requests", corrections), ("discarded_replay_tokens", discarded),
                       ("replay_seconds", (perf_counter_ns() - started) / 1e9)):
            metrics[key] = metrics.get(key, 0) + n


def batch_decode(pool, prompts, limit, eos=(), *, metrics=None, probes=None, guard=True,
                 timing=None, indices=None):
    """Decode a single fixed group with private, disposable KV state."""
    limits = token_limits(limit, len(prompts))
    if timing:
        timing.forecast(pool, prompts, indices)
    start = perf_counter_ns()
    prepared = prepare(pool, prompts)
    if timing:
        timing.prefilled((perf_counter_ns() - start) / 1e6)
    layers = _merge(prepared)
    del prepared
    outputs = [[] for _ in prompts]
    checks = {} if guard else None
    started = perf_counter_ns()
    steps = _generate(pool.model, layers, [p[-1] for p in prompts], outputs, limits, eos,
                      continuous=False, probes=probes, checks=checks, timing=timing, indices=indices)
    if timing:
        timing.decode_ms += (perf_counter_ns() - started) / 1e6
    del layers
    if metrics is not None:
        metrics["decode_steps"] = metrics.get("decode_steps", 0) + steps
        metrics["batch_tokens"] = metrics.get("batch_tokens", 0) + sum(map(len, outputs))
    if checks:
        _replay(pool, prompts, outputs, limits, eos, checks, metrics)
    return outputs


def _profile_time(layers=None):
    """Force lazy KV work to finish only during a separate profiling pass."""
    import mlx.core as mx

    if layers is not None:
        mx.eval([layer.state for layer in layers])
    mx.synchronize()
    return perf_counter_ns()


def _live_bytes(fork):
    return sum(array.nbytes for layer in fork if layer.offset
               for array in layer.keys_and_values())


def _replace_rows(layers, vacant, incoming, lengths):
    """Update only vacant rows when the packed layout can stay unchanged."""
    import mlx.core as mx
    from mlx_lm.models.cache import BatchKVCache, KVCache

    end = layers[0].size()
    # Preserve the exact physical width of a fresh merge, including when
    # the old longest row departed. Avoid an immediate full reallocation.
    if (max(lengths) != end or end - min(lengths) > layers[0].step
            or end >= layers[0].keys.shape[2]):
        return False
    padding = [end - length for length in lengths]
    padded = any(padding)
    offsets = mx.array(lengths) if padded else None
    for j, old in enumerate(layers):
        for row, fork in zip(vacant, incoming, strict=True):
            start = padding[row]
            part = fork[j]
            # Clear stale tokens even for models that inspect padded history.
            if start:
                old.keys[row:row+1, :, :start] = 0
                old.values[row:row+1, :, :start] = 0
            if start < end:
                old.keys[row:row+1, :, start:end] = part.keys[:, :, :part.offset]
                old.values[row:row+1, :, start:end] = part.values[:, :, :part.offset]
        if padded:
            layer = BatchKVCache(padding)
            layer.state = (old.keys, old.values, offsets, layer.left_padding, end)
        else:
            layer = KVCache()
            layer.state = (old.keys, old.values, end)
        layers[j] = layer
    return True


def _admit(pool, prompts, outputs, active, layers, kept, incoming, reuse, profile, staged, timing, saved=None, reserve=None):
    """Keep physical row indices on replacement, or compact survivors on a full merge."""
    measure = profile is not None and bool(kept) and bool(incoming)
    if measure:
        start = _profile_time()
    if timing and incoming:
        timing.forecast(pool, [prompts[i] for i in incoming], incoming, staged)
    before = perf_counter_ns()
    fresh = [staged.take()] if staged is not None else []
    rest = incoming[len(fresh):]
    if rest:
        fresh.extend(prepare(pool, [prompts[i] for i in rest]))
    if timing and incoming:
        timing.prefilled((perf_counter_ns() - before) / 1e6)
    if measure:
        ready = _profile_time()

    # A merge copies fresh rows into separate storage. Keep the original
    # private prefill for replay, never a mutable view of the live batch.
    if saved is not None and len(kept) + len(incoming) > 1:
        saved.update((i, (fork, 0)) for i, fork in zip(incoming, fresh, strict=True))
    replaced = False
    if reuse and kept and incoming and len(kept) + len(incoming) == len(active):
        vacant = [row for row, i in enumerate(active) if i is None]
        slots = active.copy()
        for row, i in zip(vacant, incoming, strict=True):
            slots[row] = i
        lengths = [len(prompts[i]) + len(outputs[i]) - 1 for i in slots]
        replaced = _replace_rows(layers, vacant, fresh, lengths)
    if replaced:
        active = slots
    else:
        active = [active[row] for row in kept]
        forks = [_survivor(layers, row, len(prompts[i]) + len(outputs[i]) - 1)
                 for row, i in zip(kept, active, strict=True)]
        active.extend(incoming)
        layers = _merge(forks + fresh, reserve)
    if measure:
        packed = _profile_time(layers)
        if replaced:
            survivor_bytes = sum(_live_bytes(_survivor(layers, row, lengths[row]))
                                 for row in kept)
        else:
            survivor_bytes = sum(map(_live_bytes, forks))
        copied = sum(map(_live_bytes, fresh)) + (0 if replaced else survivor_bytes)
        profile.append(dict(survivors=len(kept), incoming=incoming, reused=replaced,
                            survivor_bytes=survivor_bytes, repacked_bytes=copied,
                            prefill_ms=(ready-start)/1e6, merge_ms=(packed-ready)/1e6,
                            stall_ms=(packed-start)/1e6))
    return active, layers, replaced


def _continuous(pool, prompts, limits, eos, max_batch, metrics, probes, guard, profile, reuse, timing, chunked, cutoff, defer, live_replay):
    order = metrics["decision"]["document_order"] if defer else None
    waiting = iter(order or pool.order(prompts, limits=limits, short_first_groups=cutoff))
    staged = next_id = None
    outputs = [[] for _ in prompts]
    active, layers = [], None
    checks = {}
    deferred = {}
    lead = metrics["decision"]["lead_request"] if defer else None
    limit = metrics["decision"]["checkpoint_limit"] if defer else 0
    saved = {} if limit else None
    reserve = metrics.get("decision", {}).get("kv_reserve") if metrics else None

    def drain():
        _replay(pool, prompts, outputs, limits, eos, deferred, metrics, refresh=False, saved=saved)
        deferred.clear()

    def flush_before_miss(indices):
        if not deferred:
            return
        for i in indices:
            key = pool.key(prompts[i])
            if key is not None and not pool.resident(key):
                drain()
                break

    def start_row(i):
        timing.forecast(pool, [prompts[i]], [i])
        started = perf_counter_ns()
        private = prepare(pool, [prompts[i]])[0]
        timing.prefilled((perf_counter_ns()-started)/1e6)
        started = perf_counter_ns()
        _generate(pool.model, private, [prompts[i][-1]], [outputs[i]], [1], eos,
                  continuous=False, timing=timing, indices=[i],
                  probes=[probes.get(i)] if probes else None)
        timing.decode_ms += (perf_counter_ns()-started)/1e6
        return private

    steps = refills = batch_tokens = reused = 0
    wave = metrics["decision"]["first_wave"] if defer else None
    if wave:
        indices = list(islice(waiting, len(wave)))
        if sorted(indices) != sorted(wave):
            raise RuntimeError("Initial wave disagrees with the scheduler")
        # Private forks are consumed by the first merge, never checkpointed.
        # Pack survivors in the original order after all have advanced once.
        forks = {}
        cache_aware = metrics["decision"]["cache_aware"]
        pending = wave.copy()
        actual = []
        while pending:
            # Finish pending users of the oldest prefix before a cold
            # admission would evict it. The physical merge order is fixed.
            key = pool.key(prompts[pending[0]])
            victim = (pool.next_eviction() if cache_aware and key is not None
                      and not pool.resident(key) else None)
            pos = 0
            if victim is not None:
                pos = next((j for j, row in enumerate(pending)
                            if pool.key(prompts[row]) == victim), 0)
            i = pending.pop(pos)
            actual.append(i)
            forks[i] = start_row(i)
            steps += 1
            if limits[i] == 1 or outputs[i][-1] in eos:
                batch_tokens += 1
                del forks[i]
        metrics["decision"]["first_wave"] = actual
        active = [i for i in indices if i in forks]
        layers = _merge([forks[i] for i in active], reserve) if active else None
        del forks
    elif lead is not None:
        if next(waiting) != lead:
            raise RuntimeError("First admission disagrees with the scheduler")
        layers = start_row(lead)
        steps = 1
        if outputs[lead][-1] in eos:
            batch_tokens = 1
            layers = None
        else:
            active = [lead]
            if saved is not None:
                saved[lead] = (layers, 1)
    while True:
        kept = [row for row, i in enumerate(active) if i is not None]
        incoming = [] if next_id is None else [next_id]
        incoming.extend(islice(waiting, max_batch - len(kept) - len(incoming)))
        if not kept and not incoming:
            break
        if limit > 1:
            # Full-width control retains side rows until their slots are needed.
            for i in list(saved):
                if len(saved) + len(incoming) <= limit:
                    break
                if i not in active:
                    del saved[i]
        if kept and incoming:
            refills += 1
        flush_before_miss(incoming)
        handoff = (saved and lead in saved and not incoming and len(kept) == 1
                   and active[kept[0]] == lead and timing.fp16_checked
                   and metrics["decision"]["handoff_steps"] is not None)
        if handoff and reserve is not None and lead not in checks:
            # Keep checking the survivor and retain its checkpoint for any
            # later flag. A clean prefix alone does not justify a replay.
            shared = len(outputs[lead]) - 1
            if metrics["decision"]["cache_aware"] or shared > limits[lead] - len(outputs[lead]):
                handoff = False
        if wave and not incoming:
            # The initial merge already packed every live row.
            replaced = False
        elif handoff:
            from .replay import verify_prefix

            # All peers are done. Verify every batched prediction before
            # resuming single-row generation from the trusted private cache.
            started = perf_counter_ns()
            layers, _ = saved.pop(lead)
            active = [lead]
            before = outputs[lead]
            verified, dropped = verify_prefix(pool.model, layers, before[0], before[1:], eos)
            checks.pop(lead, None)
            outputs[lead] = before[:1] + verified
            metrics["checkpoint_hits"] += 1
            metrics["handoff_verified"] = len(verified)
            metrics["replayed_tokens"] += len(verified)
            metrics["replayed_requests"] += 1
            metrics["corrected_requests"] += int(outputs[lead] != before)
            metrics["discarded_replay_tokens"] += dropped
            metrics["replay_seconds"] += (perf_counter_ns()-started)/1e9
            if outputs[lead][-1] in eos:
                batch_tokens += len(before)
                break
            replaced = False
        else:
            active, layers, replaced = _admit(pool, prompts, outputs, active, layers, kept,
                                              incoming, reuse, profile, staged, timing,
                                              saved if limit > 1 else None, reserve)
        wave = None
        if saved:
            metrics["peak_checkpoints"] = max(metrics["peak_checkpoints"], len(saved))
        staged = next_id = None
        if chunked:
            next_id = next(waiting, None)
            if next_id is not None:
                flush_before_miss([next_id])
                staged = _Staged(pool, prompts[next_id], metrics)
        reused += int(replaced)
        local = {} if guard and not handoff else None
        # Capture offsets before lookahead. At EOS the physical end can be
        # one step beyond the output, so reconstructing them later is unsafe.
        origins = None
        if local is not None and live_replay:
            end = layers[0].size()
            origins = {i: (row, end - (len(prompts[i])-1 + len(outputs[i])))
                       for row, i in enumerate(active)}
        started = perf_counter_ns()
        steps += _generate(pool.model, layers, [(outputs[i] or prompts[i])[-1] for i in active],
                           [outputs[i] for i in active], [limits[i] for i in active], eos,
                           continuous=True, checks=local, timing=timing, indices=active, staged=staged,
                           probes=[probes.get(i) for i in active] if probes else None)
        if timing:
            timing.decode_ms += (perf_counter_ns() - started) / 1e6
        if local:
            checks.update((active[row], count) for row, count in local.items())
        finished = {}
        for row, i in enumerate(active):
            if len(outputs[i]) == limits[i] or outputs[i][-1] in eos:
                active[row] = None
                batch_tokens += len(outputs[i])
                if i in checks:
                    finished[i] = checks.pop(i)
                elif saved is not None:
                    saved.pop(i, None)
        if finished and origins is not None:
            # Consume each view before admitting another row or releasing
            # the batch. No copy of the entire batch survives a refill.
            _replay(pool, prompts, outputs, limits, eos, finished, metrics, saved=saved,
                    live=(layers, origins))
            finished.clear()
        if all(i is None for i in active):
            layers = None
            active = []
        # Deferred checks store counts. Private checkpoints have a separate width limit.
        if finished and defer:
            keys = [pool.key(prompts[i]) for i in finished]
            if all(key is None or pool.resident(key) for key in keys):
                # Preserve immediate replay's LRU order. Replaying later with
                # a second refresh can evict a still-active document.
                for key in keys:
                    if key is not None:
                        pool.touch(key)
                deferred.update(finished)
                metrics["deferred_checks"] += len(finished)
                continue
            if deferred:
                drain()
        if finished:
            _replay(pool, prompts, outputs, limits, eos, finished, metrics, saved=saved)
    if deferred:
        drain()
    if metrics is not None:
        metrics.update(decode_steps=steps, refills=refills, reused_refills=reused,
                       batch_tokens=batch_tokens, idle_slots=max_batch * steps - batch_tokens)
    return outputs


def decode_many(pool, prompts, limit, eos=(), *, max_batch=4, pad=False,
                continuous=False, metrics=None, probes=None, guard=True, refill_profile=None,
                reuse_rows=True, scheduler=None, chunked_prefill=False, live_replay=None):
    """Return IDs in submission order. Continuous batches always allow mixed lengths.

    limit accepts either a shared positive integer or one cap per prompt.
    guard rechecks close FP16 decisions serially. This heuristic can miss larger shifts.
    Optional diagnostic probes are keyed by original request index.
    Pass an AdaptiveScheduler instead of continuous=True to choose per queue.
    Its fixed alternative always pads. chunked_prefill=True stages one waiting
    prompt in continuous mode, keeping the same 512-token prefill boundaries.
    live_replay controls reuse of the prompt portion of completed continuous
    rows during verification. None enables it only under the static selector.
    Fixed execution always uses the original replay path.
    Set reuse_rows=False to force full repacking on continuous refills.
    Pass a list as refill_profile for synchronized, untimed continuous diagnostics.
    """
    if type(max_batch) is not int or max_batch < 1 or any(not p for p in prompts):
        raise ValueError("Use a positive batch size and nonempty prompts")
    limits = token_limits(limit, len(prompts))
    if scheduler is not None and continuous:
        raise ValueError("Choose either a scheduler or explicit continuous batching")
    if chunked_prefill and not continuous and scheduler is None:
        raise ValueError("Interleaving needs continuous batching or an adaptive scheduler")
    if metrics is not None:
        metrics.pop("decision", None)
    if live_replay is not None and type(live_replay) is not bool:
        raise ValueError("live_replay must be True, False or None")
    if live_replay and metrics is None:
        metrics = {}
    profile_start = len(refill_profile) if refill_profile is not None else 0
    timing = _Timing(len(prompts)) if metrics is not None or scheduler is not None else None
    cutoff = 0
    if scheduler is not None:
        if metrics is None:
            metrics = {}
        if scheduler.individual_stalls:
            timing.forecaster = scheduler
        decision = scheduler.plan(pool, prompts, limits, max_batch, guard=guard, chunked=chunked_prefill,
                                  eos_enabled=bool(eos))
        continuous = decision["schedule"] == "continuous"
        if decision.get("selected_policy") == "continuous":
            chunked_prefill = False
        cutoff = decision["short_first_groups"]
        metrics["decision"] = decision
        pad = True
    if metrics is not None:
        metrics.update(schedule="continuous" if continuous else "fixed",
                       checkpoint_hits=0, peak_checkpoints=0, handoff_verified=0,
                       deferred_checks=0, staged_tokens=0, staged_chunks=0, staged_ms=0, reused_refills=0)
        metrics.update(live_replays=0, live_prompt_tokens=0, replayed_requests=0, replayed_tokens=0, corrected_requests=0,
                       discarded_replay_tokens=0, replay_seconds=0)
    if continuous:
        if live_replay is None:
            live_replay = scheduler is not None and "selected_policy" in decision
        outputs = _continuous(pool, prompts, limits, eos, max_batch, metrics, probes, guard,
                              refill_profile, reuse_rows, timing, chunked_prefill, cutoff,
                              scheduler is not None and scheduler.stall_aware
                              and decision.get("selected_policy", "adaptive") == "adaptive", live_replay)
    else:
        outputs = _fixed(pool, prompts, limits, eos, max_batch, pad, metrics, probes, guard, timing)
    if timing:
        decode_ms = max(0, timing.decode_ms - metrics["staged_ms"])
        metrics.update(fp16_checks=timing.checks, prefill_stalls=timing.stalls, prefill_ms=timing.prefill_ms + metrics["staged_ms"],
                       first_token_ms=timing.first, max_token_gap_ms=timing.max_gap,
                       median_first_token_ms=median(timing.first) if prompts else None,
                       p95_first_token_ms=sorted(timing.first)[ceil(.95*len(prompts))-1] if prompts else None,
                       decode_ms=decode_ms, fp16_checked=timing.fp16_checked)
        if scheduler is not None:
            new_refills = refill_profile[profile_start:] if refill_profile is not None else None
            scheduler.observe_prefill(decision["predicted_prefill_ms"], metrics["prefill_ms"])
            scheduler.observe(outputs, limits, decode_ms, metrics["decode_steps"], new_refills,
                              prompts=prompts, eos_enabled=bool(eos), checks=timing.checks)
            scheduler.record_replay(prompts, limits, max_batch, metrics)
    return outputs


def _fixed(pool, prompts, limits, eos, max_batch, pad, metrics, probes, guard, timing):
    outputs = [None] * len(prompts)
    if metrics is not None:
        metrics.update(decode_steps=0, refills=0, batch_tokens=0)
    for indices in batches(pool, prompts, max_batch, pad=pad):
        results = batch_decode(pool, [prompts[i] for i in indices],
                               [limits[i] for i in indices], eos, metrics=metrics, guard=guard,
                               timing=timing, indices=indices,
                               probes=[probes.get(i) for i in indices] if probes else None)
        for i, output in zip(indices, results, strict=True):
            outputs[i] = output
    if metrics is not None:
        metrics["idle_slots"] = max_batch * metrics["decode_steps"] - metrics["batch_tokens"]
    return outputs
