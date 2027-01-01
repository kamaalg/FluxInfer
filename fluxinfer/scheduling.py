"""Opt-in offline scheduling with a bounded history of observed early stops."""
from collections import deque
from heapq import heappop, heappush
from math import ceil, expm1, isfinite, log1p, sqrt
from statistics import mean, median, pstdev

from .prefix import BLOCK


def _units(n):
    return ceil(n / BLOCK) + n / 64


def _prefill_costs(pool, prompts, groups, unit_ms, rates):
    """One launch per chunk plus token work. Charge cold prefixes once per group."""
    def cost(n, kind):
        return _units(n) * rates.get(kind, unit_ms)

    suffix = [0.0] * len(prompts)
    cold = {}
    for group in groups:
        key = pool.key(prompts[group[0]])
        shared = pool.length if key is not None else 0
        for i in group:
            suffix[i] = cost(len(prompts[i])-1-shared, "private")
        if shared and not pool.resident(key):
            cold[group[0]] = cost(shared, "cold")
    return suffix, cold


def _simulate(order, durations, width, costs=None, step_ms=0, refill_ms=0, chunks=None, long_rows=()):
    """Estimate decode steps before each admission and the final completion."""
    starts = []
    active = []
    refills = now = 0
    tail = ceil(.95 * len(order))
    prefill = tail_ms = peak = wave = long_wait = 0.0
    for rank, i in enumerate(order, 1):
        if len(active) == width:
            now = heappop(active)
            while active and active[0] == now:
                heappop(active)
            refills += bool(active)
        if costs is not None:
            prefill += costs[i]
            if not starts or now != starts[-1]:
                wave = costs[i]
                # The first waiting row can prepare one chunk per interior step.
                if starts and chunks and now - starts[-1] >= chunks[i] + 2:
                    wave = 0.0
            else:
                wave += costs[i]
            peak = max(peak, wave)
            # Every request admitted together waits for the entire wave.
            if rank == tail:
                tail_ms = (now + 1)*step_ms + refills*refill_ms + prefill
            elif rank > tail and now == starts[tail-1]:
                tail_ms += costs[i]
        if i in long_rows:
            long_wait = now * step_ms + prefill + refills * refill_ms
        starts.append(now)
        heappush(active, now + durations[i])
    return (max(active, default=0), refills, median(starts) if starts else 0,
            mean(starts) if starts else 0, starts[-1] if starts else 0, tail_ms, peak, long_wait)


def _order(groups, caps, short_first):
    return [i for j, group in enumerate(groups)
            for i in sorted(group, key=caps.__getitem__, reverse=j >= short_first)]


def _admission_plan(groups, caps, width, scenarios, step_ms, refill_ms, enabled, prefill=None):
    """Compare prefix-preserving orders against longest-cap-first."""
    def evaluate(k):
        order = _order(groups, caps, k)
        costs = None
        if prefill is not None:
            suffix, cold = prefill
            costs = suffix.copy()
            pos = 0
            for group in groups:
                costs[order[pos]] += cold.get(group[0], 0)
                pos += len(group)
        return [_simulate(order, d, width, costs, step_ms, refill_ms) for d in scenarios]

    # Don't reorder for a tail difference smaller than the uncertainty
    # allowance on the common prefill estimate.
    tolerance = .05 * (sum(prefill[0]) + sum(prefill[1].values())) if prefill else 0
    base = evaluate(0)
    best, cutoff, benefit = base, 0, 0.0
    if enabled and len(groups) > 1 and len(set(caps)) > 1 and len(caps) > width:
        # Keep the final document longest-first to limit idle tails.
        for k in sorted({len(groups)//2, len(groups)-1}):
            trials = evaluate(k)
            gains = []
            for old, new in zip(base, trials, strict=True):
                extra = (new[0]-old[0])*step_ms + (new[1]-old[1])*refill_ms
                # Bound projected queue cost and avoid delaying the last
                # admission. All orders have the same modeled total prefill.
                if extra > 0.05 * old[0]*step_ms or new[4] > old[4]:
                    break
                wait_saved = (old[2] + old[3] - new[2] - new[3]) * step_ms / 2
                # Give p95 twice the weight of average/median wait savings.
                delta = old[5] - new[5]
                tail_gain = max(0, delta - tolerance) + min(0, delta + tolerance)
                gains.append(wait_saved - max(0, extra) + 2 * tail_gain)
            else:
                score = mean(gains) - pstdev(gains)
                if score > benefit:
                    best, cutoff, benefit = trials, k, score
    return cutoff, best, benefit


def _document_plan(pool, prompts, groups, caps, width, scenarios, costs, step, refill, chunked, cutoff, prioritize,
                   promote=False):
    """Compare prefix orders and optional long-row promotion, preserving resident priority."""
    default = _order(groups, caps, cutoff)
    if not groups:
        return None, None, 0.0
    long_rows = {i for i, n in enumerate(caps) if n >= 64} if prioritize else set()
    if len(long_rows) > width:
        long_rows.clear()
    suffix, cold = costs
    chunks = [ceil((len(p)-1 - (pool.length if len(p)>pool.length else 0))/BLOCK)
              for p in prompts] if chunked else None

    root = {i: group[0] for group in groups for i in group}

    def evaluate(order):
        work = suffix.copy()
        count = chunks.copy() if chunks else None
        pending_cold = cold.copy()
        for i in order:
            cost = pending_cold.pop(root[i], 0)
            if cost:
                work[i] += cost
                if count:
                    count[i] += pool.length // BLOCK
        trials = [_simulate(order, d, width, work, step, refill, count, long_rows) for d in scenarios]
        return trials

    base = evaluate(default)
    best_gain = 0.0
    best_order = best_trials = None
    # Never displace a resident prefix to start a cold document sooner.
    split = sum(pool.resident(pool.key(prompts[g[0]])) for g in groups)
    ready, pending = groups[:split], groups[split:]
    if len(pending) > 1 and len(caps) > width:
        candidates = [sorted(pending, key=lambda g: -max(caps[i] for i in g)),
                      sorted(pending, key=lambda g: -sum(caps[i] for i in g))]
        # Probe moving one late document forward without splitting its prefix.
        candidates.extend([g] + pending[:j] + pending[j+1:]
                          for j, g in enumerate(pending[:8]) if j)
        seen = set()
        for candidate in candidates:
            layout = ready + candidate
            order = _order(layout, caps, 0)
            if layout == groups or tuple(order) in seen:
                continue
            seen.add(tuple(order))
            trials = evaluate(order)
            gains = []
            for a, b in zip(base, trials, strict=True):
                saved = (a[0]-b[0])*step + (a[1]-b[1])*refill
                # Penalize a larger blocking wave or later p95 admission.
                median_penalty = max(0, b[2]-a[2]) * step * .25
                priority = .5 * (a[7]-b[7]) if saved >= 0 else min(0, a[7]-b[7])
                gains.append(saved + priority - max(0, b[6]-a[6]) - max(0, b[5]-a[5]) - median_penalty)
            gain = mean(gains) - pstdev(gains)
            if gain > max(step, best_gain):
                best_gain, best_order, best_trials = gain, order, trials
    # Whole-document permutations can strand a long row behind several
    # short siblings. Prioritize long rows when the first batch can fit them.
    chosen = best_order or default
    if promote and long_rows and len(long_rows) < width:
        wave = chosen[:width]
        missing = long_rows.difference(wave)
        if missing or (len(long_rows) == 1 and chosen[0] not in long_rows):
            promoted = sorted(chosen, key=lambda i: (
                not pool.resident(pool.key(prompts[i])), i not in long_rows))
            lengths = [len(prompts[i]) for i in promoted[:width]]
            if (long_rows.issubset(promoted[:width]) and max(lengths)-min(lengths) < BLOCK
                    and promoted != chosen):
                candidate = evaluate(promoted)
                if all(b[0] <= a[0] for a, b in zip(best_trials or base, candidate, strict=True)):
                    best_order, best_trials = promoted, candidate
    return best_order, best_trials, mean(t[6] for t in best_trials or base)


def _chat_like(prompts, caps):
    """A shape proxy only. The scheduler has no tokenizer or prompt text."""
    return bool(caps) and min(caps) >= 16 and all(8 <= len(p) <= 128 for p in prompts)


def _replay_expectation(n, hazard):
    """Probability of any flag and expected last flagged position, counting from one."""
    prob = -expm1(n * log1p(-hazard))
    return prob, n - prob * (1-hazard)/hazard


def _exposed_rows(order, durations, width):
    """A row needs FP16 checks iff its initial generation has a peer."""
    active = []
    pos = now = 0
    exposed = set()
    while pos < len(order):
        if active:
            now = heappop(active)
            while active and active[0] == now:
                heappop(active)
        incoming = order[pos:pos+width-len(active)]
        if len(active) + len(incoming) > 1:
            exposed.update(incoming)
        for i in incoming:
            heappush(active, now + durations[i])
        pos += len(incoming)
    return exposed


def _select_policy(plan, groups, batches, caps, width, scenarios, costs, chunked):
    """Compare the proposed order with static controls before admitting any rows."""
    step, refill = plan["step_ms"], plan["refill_ms"]
    static = _order(groups, caps, 0)
    proposed = plan["document_order"] or _order(groups, caps, plan["short_first_groups"])
    suffix, cold = costs
    roots = {i: g[0] for g in groups for i in g}
    long_rows = {i for i, cap in enumerate(caps) if cap >= 64}

    def work(order):
        pending = cold.copy()
        return [suffix[i] + pending.pop(roots[i], 0) for i in order]

    # Initial predictions wait for every prefill in the batch. A later row
    # must also wait for a free slot. Count cold prefixes once per group.
    def first(order, fixed):
        if not long_rows:
            return 0.0
        elapsed = 0.0
        remaining = set(long_rows)
        if fixed:
            for batch in batches:
                elapsed += sum(suffix[i] + cold.get(i, 0) for i in batch)
                remaining.difference_update(batch)
                if not remaining:
                    return elapsed + step
                elapsed += step * max(caps[i] for i in batch)
        last = max(order.index(i) for i in long_rows)
        starts = []
        slots = []
        for i in order:
            now = heappop(slots) if len(slots) == width else 0
            starts.append(now)
            heappush(slots, now + caps[i])
        return (starts[last]+1)*step + sum(t for t, s in zip(work(order), starts)
                                           if s <= starts[last])

    static_trials = [_simulate(static, d, width) for d in scenarios]
    prefill = plan["predicted_prefill_ms"]
    # Price only the extra replay exposure relative to fixed. The shared
    # replay component is common to all modes and cancels in the comparison.
    fixed_cost = prefill + step * plan["fixed_steps"] + plan["fixed_replay_ms"]
    plain = prefill + mean(s*step + n*refill for s, n, *_ in static_trials)
    plain += plan["continuous_replay_ms"]
    if plan["replay_sources"] < 2:
        plain += sum(r["priced_delta_ms"] for r in plan["long_replay"])
    estimates = dict(fixed=fixed_cost, continuous=plain)
    # Only interior decode steps can stage a waiting prompt. Limit the credit
    # to one launch per refill, and charge scheduling for each staged row.
    if chunked:
        overlap = mean(min(n, max(0, s-2*n)) for s, n, *_ in static_trials)
        estimates["chunked"] = plain + .1*refill*max(0, len(caps)-width) - min(
            sum(work(static)[width:]), overlap*.5*refill)
    best = min(estimates, key=estimates.get)
    adaptive = (prefill + plan["continuous_steps"]*step + plan["expected_refills"]*refill
                + plan["continuous_replay_ms"] + plan["extra_replay_ms"])
    if chunked:
        adaptive += estimates["chunked"] - plain
    if plan["first_wave"]:
        adaptive += (len(plan["first_wave"])-1)*step
    elif plan["lead_request"] is not None:
        adaptive += step
    if plan["schedule"] == "fixed":
        adaptive = fixed_cost
    gain = estimates[best] - adaptive
    margin = step + step*pstdev(t[0] for t in static_trials)
    # Keep a safety margin for cold-start error in the 525 ms first-token goal.
    static_wait = first(static, best == "fixed")
    priority = (plan["schedule"] == "continuous" and static_wait > 420 and
                (plan["first_wave"] or plan["lead_request"] is not None or
                 first(proposed, False) < static_wait))
    win = gain > margin
    choice = "adaptive" if win or priority else best
    plan.update(selected_policy=choice, static_estimates_ms=estimates,
                static_best=best, adaptive_estimate_ms=adaptive,
                adaptive_gain_ms=gain, uncertainty_ms=margin, predicts_win=win,
                static_long_wait_ms=static_wait, latency_override=bool(priority and not win))
    if choice != "adaptive":
        plan.update(schedule="fixed" if best == "fixed" else "continuous",
                    document_order=None, first_wave=None, short_first_groups=0,
                    checkpoint_limit=0, lead_request=None, handoff_steps=None,
                    kv_reserve=None if best == "fixed" else max(caps))


class AdaptiveScheduler:
    """Keep one instance per model, batch width and workload family."""

    def __init__(self, *, step_ms=12.0, refill_ms=11.0, replay_aware=True,
                 latency_aware=True, stall_aware=True, individual_stalls=True,
                 request_aware=True, risk_margin=1.0, long_first=True, compact=True, early_wave=True,
                 cache_aware=True, predict_static=False):
        if not isfinite(step_ms) or not isfinite(refill_ms) or step_ms <= 0 or refill_ms < 0:
            raise ValueError("Use a positive step time and nonnegative refill time")
        if not isfinite(risk_margin) or not 0 <= risk_margin <= 1:
            raise ValueError("Use a replay risk margin between zero and one")
        self.risk_margin = risk_margin
        self.step_ms = step_ms
        self.refill_ms = refill_ms
        self.stops = deque(maxlen=128)
        self.replay_aware = replay_aware
        self._replays = deque(maxlen=64)
        self.latency_aware = latency_aware
        self.stall_aware = stall_aware and latency_aware
        self.individual_stalls = individual_stalls and self.stall_aware
        self.request_aware = request_aware and self.individual_stalls
        self.long_first = long_first and self.request_aware
        self.compact = compact and self.long_first
        self.early_wave = early_wave and self.compact
        self.cache_aware = cache_aware and self.early_wave
        self.predict_static = predict_static and self.cache_aware
        self._chat_stops = deque(maxlen=128)
        self._long_checks = deque(maxlen=128)
        self.prefill_unit_ms = 10.0
        self._stall_rates = {}
        self._latencies = deque(maxlen=64)

    @staticmethod
    def _workload(prompts, caps, width):
        # Keep a bounded summary of lengths and caps, never prompt or output IDs.
        lengths = tuple(map(len, prompts))
        count = max(1, len(caps))
        bucket = (width, (sum(lengths) // count).bit_length(),
                  (sum(caps) // count).bit_length())
        return bucket, hash((lengths, tuple(caps)))

    def record_replay(self, prompts, caps, width, metrics):
        """Learn from a completed guarded queue, including zero-replay runs."""
        if not self.replay_aware or not metrics["fp16_checked"] or not metrics["batch_tokens"]:
            return
        bucket, layout = self._workload(prompts, caps, width)
        mode = metrics["schedule"]
        cutoff = metrics.get("decision", {}).get("short_first_groups", 0)
        if cutoff:
            mode = f"continuous:{cutoff}"
        order = metrics.get("decision", {}).get("document_order")
        if order:
            mode = ("continuous", hash(tuple(order)))
        if metrics.get("median_first_token_ms") is not None:
            self._latencies.append((bucket, layout, mode, metrics["median_first_token_ms"],
                                    metrics["p95_first_token_ms"], metrics["replay_seconds"]*1000))
        self._replays.append((bucket, layout, mode, metrics["batch_tokens"],
                              metrics["replay_seconds"] * 1000))

    def _predict_replay(self, workload, tokens, mode):
        bucket, layout = workload
        totals = {}
        all_tokens = all_ms = 0
        for key, shape, schedule, count, elapsed in self._replays:
            if key != bucket:
                continue
            all_tokens += count
            all_ms += elapsed
            if shape == layout and schedule in ("fixed", mode):
                n, ms = totals.get(schedule, (0, 0))
                totals[schedule] = n + count, ms + elapsed
        # Different padding patterns can reverse which schedule costs more.
        # Only let comparable, two-sided evidence change the schedule.
        costs = {mode: tokens * ms / n for mode, (n, ms) in totals.items()}
        pooled = tokens * all_ms / all_tokens if all_tokens else 0.0
        common = next(iter(costs.values()), pooled)
        return costs.get("fixed", common), costs.get(mode, common), len(costs)

    def _latency_adjustment(self, workload, mode, replay_delta):
        samples = {"fixed": [], mode: []}
        for bucket, layout, schedule, middle, tail, replay in self._latencies:
            if (bucket, layout) == workload and schedule in samples:
                samples[schedule].append(((middle + tail) / 2, replay))
        count = min(map(len, samples.values()))
        if not count:
            return 0.0, 0.0, 0
        fixed, continuous = samples.values()
        # Shrink sparse replay differences toward the common-cost prior.
        # Dispersion across runs further discounts unstable estimates.
        noise = sum(pstdev(r for _, r in rows) for rows in samples.values())
        weight = count / (count + 1) * abs(replay_delta) / max(1e-9, abs(replay_delta) + noise)
        gain = median(t for t, _ in fixed) - median(t for t, _ in continuous)
        spread = sum(pstdev(t for t, _ in rows) for rows in samples.values())
        latency = max(0, abs(gain) - spread) * (1 if gain > 0 else -1)
        return weight, latency, count

    def forecast_stall(self, pool, incoming, staged_prefix=0, staged_private=0):
        """Predict blocking prompt work immediately before a batch enters."""
        seen = set()
        private = shared = 0.0
        for j, prompt in enumerate(incoming):
            key = pool.key(prompt)
            prefix = pool.length if key is not None else 0
            done = staged_private if j == 0 else 0
            if key is not None and key not in seen and not pool.resident(key):
                shared += _units(prefix - (staged_prefix if j == 0 else 0))
                seen.add(key)
            # Staging may have finished a previously cold prefix.
            private += _units(max(0, len(prompt)-1-prefix-done))
        units = private + shared
        kind = "cold" if shared else "private"
        rate = self._stall_rates.get(kind, self.prefill_unit_ms)
        return dict(kind=kind, units=units, predicted_ms=units * rate)

    def observe_stall(self, forecast, elapsed):
        if forecast["units"] and elapsed > 0:
            kind = forecast["kind"]
            prior = self._stall_rates.get(kind, self.prefill_unit_ms)
            sample = elapsed / forecast["units"]
            self._stall_rates[kind] = .75 * prior + .25 * max(prior/2, min(2*prior, sample))

    def _long_replay(self, caps, batches, order, scenarios, width, private):
        long_rows = [i for i, cap in enumerate(caps) if cap >= 64]
        if not long_rows:
            return []
        # Smooth observed near ties with four events over 128 checked tokens.
        checked = sum(n for n, _ in self._long_checks)
        hazard = (4 + sum(k for _, k in self._long_checks)) / (128 + checked)
        # Beta(4, 124) posterior standard deviation. Use a conservative rate
        # to avoid overriding the decode estimate on weak cold-start evidence.
        sigma = sqrt(hazard * (1-hazard) / (129 + checked))
        priced = hazard - self.risk_margin * sigma
        fixed = {i for batch in batches if len(batch) > 1 for i in batch}
        exposure = [_exposed_rows(order, d, width) for d in scenarios]
        rows = []
        for i in long_rows:
            probabilities, lengths, continuous, deltas = [], [], [], []
            for d, peers in zip(scenarios, exposure, strict=True):
                prob, length = _replay_expectation(d[i], hazard)
                cost = length * .75 * self.step_ms + prob * private[i]
                probabilities.append(prob)
                lengths.append(length)
                continuous.append(cost if i in peers else 0.0)
                q, last = _replay_expectation(d[i], priced)
                delta = int(i in peers) - int(i in fixed)
                deltas.append(delta * (last * .75 * self.step_ms + q * private[i]))
            expected = mean(lengths)
            risk = mean(probabilities)
            rows.append(dict(index=i, near_tie_rate=hazard, checked_history=checked,
                             probability_if_batched=risk, expected_checked_prefix=expected,
                             priced_rate=priced, priced_delta_ms=mean(deltas),
                             fixed_ms=(expected * .75 * self.step_ms + risk * private[i])
                             if i in fixed else 0.0, continuous_ms=mean(continuous)))
        return rows

    def plan(self, pool, prompts, caps, width, *, guard=True, chunked=False, eos_enabled=True):
        groups = list(pool.groups(prompts))
        batches = [group[j:j+width] for group in groups for j in range(0, len(group), width)]
        chat = self.request_aware and eos_enabled and _chat_like(prompts, caps)
        history = list(self.stops) or [None]
        if chat:
            # Mix brief answers and cap-censored responses on the first queue.
            history = list(self._chat_stops) or [8, 12, None, 16, None, 10, 20, None]
        elif self.request_aware and not eos_enabled:
            history = [None]
        scenarios = []
        for shift in range(min(8, len(history))):
            stops = (history[(i+shift) % len(history)] for i in range(len(caps)))
            scenarios.append([min(cap, stop) if stop else cap
                              for cap, stop in zip(caps, stops, strict=True)])
        fixed = mean(sum(max(d[i] for i in batch) for batch in batches) for d in scenarios)
        tokens = mean(map(sum, scenarios))
        costs = _prefill_costs(pool, prompts, groups, self.prefill_unit_ms, self._stall_rates) if self.stall_aware else None
        prefill_ms = sum(costs[0]) + sum(costs[1].values()) if costs else 0.0
        cutoff, trials, benefit = _admission_plan(groups, caps, width, scenarios, self.step_ms,
                                                   self.refill_ms, self.latency_aware, costs)
        order = peak = None
        if self.individual_stalls:
            order, alternate, peak = _document_plan(pool, prompts, groups, caps, width, scenarios,
                                                    costs, self.step_ms, self.refill_ms, chunked, cutoff,
                                                    self.long_first, self.early_wave)
            if alternate:
                trials, cutoff, benefit = alternate, 0, 0.0
        continuous, refills, wait, _, _, tail, _, _ = map(mean, zip(*trials))
        fixed_ms = continuous_ms = latency = 0.0
        weight = 1.0
        sources = pairs = 0
        risks = []
        risk_cost = 0.0
        if guard and self.replay_aware and width > 1 and len(caps) > 1:
            workload = self._workload(prompts, caps, width)
            mode = f"continuous:{cutoff}" if cutoff else "continuous"
            if order:
                mode = ("continuous", hash(tuple(order)))
            fixed_ms, continuous_ms, sources = self._predict_replay(workload, tokens, mode)
            if self.request_aware:
                risks = self._long_replay(caps, batches, order or _order(groups, caps, cutoff),
                                          scenarios, width, costs[0])
                # Paired measurements already include replay. For sparse layouts
                # add only differential exposure, never the full common cost.
                if sources < 2:
                    risk_cost = sum(r["priced_delta_ms"] for r in risks)
            if self.latency_aware and sources == 2:
                weight, latency, pairs = self._latency_adjustment(workload, mode, fixed_ms-continuous_ms)
                if not pairs:
                    weight = 1.0
        decode_gain = (fixed - continuous) * self.step_ms - refills * self.refill_ms
        saved = decode_gain + fixed_ms - continuous_ms
        # Limit the latency preference to 5% of modeled fixed decode time.
        limit = 0.05 * fixed * self.step_ms
        score = decode_gain + weight * (fixed_ms - continuous_ms) + max(-limit, min(limit, latency))
        # A private first step gives a long row a trusted checkpoint. If
        # its peers finish first, bound verification by the shared portion.
        lead = handoff = None
        if self.long_first and width > 1 and len(caps) > 1:
            sequence = order or _order(groups, caps, cutoff)
            first = sequence[0]
            if caps[first] >= 64:
                lead = first
                if sources < 2 and risks:
                    span = mean(_simulate(sequence[1:], d, width-1)[0] for d in scenarios)
                    row = next(r for r in risks if r["index"] == first)
                    if span + 1 < caps[first] and .75 * self.step_ms * span < row["continuous_ms"]:
                        handoff = int(span)
                        risk_cost -= max(0, row["priced_delta_ms"] - .75*self.step_ms*span)
        # A one-token offset can change padding and FP16 replay. Avoid the
        # separate first step for a wide initial wave without a serial tail.
        wide_start = False
        if self.compact and lead is not None and handoff is None:
            lengths = [len(prompts[i]) for i in sequence[:width]]
            wide_start = max(lengths) - min(lengths) >= BLOCK
            if wide_start:
                lead = None
        # Keep the same set of rows and merge positions. Only change which
        # prompts get a private first prediction before waiting for the rest.
        first_wave = None
        if self.early_wave and handoff is None and width > 1 and len(caps) > 1:
            wave = sequence[:width]
            priority = sum(caps[i] >= 64 for i in wave)
            lengths = [len(prompts[i]) for i in wave]
            # Wide padding can amplify FP16 differences in the first KV update.
            if 1 < priority < len(wave) and max(lengths) - min(lengths) < BLOCK:
                first_wave = sorted(wave, key=lambda i: (
                    not pool.resident(pool.key(prompts[i])), caps[i] < 64))
                lead = None
                # Each private prediction replaces one shared decode step
                # across this wave. Charge the extra launches to the plan.
                score -= (len(wave)-1) * self.step_ms
        score -= risk_cost
        checkpoint_limit = 0
        if score > 0 and guard and lead is not None:
            checkpoint_limit = int(handoff is not None) if self.compact else width
        plan = dict(schedule="continuous" if score > 0 else "fixed",
                    checkpoint_limit=checkpoint_limit, wide_start=wide_start,
                    first_wave=first_wave if score > 0 else None,
                    cache_aware=self.cache_aware,
                    kv_reserve=max(caps) if score > 0 and self.early_wave else None,
                    lead_request=lead if score > 0 else None,
                    handoff_steps=handoff if score > 0 else None,
                    long_replay=risks, extra_replay_ms=risk_cost,
                    chat_stop_source=("history" if self._chat_stops else "prior") if chat else None,
                    expected_early_stops=mean(sum(n < cap for n, cap in zip(d, caps))
                                              for d in scenarios),
                    document_order=order if score > 0 else None, continuous_peak_prefill_ms=peak,
                    predicted_prefill_ms=prefill_ms, continuous_p95_admission_ms=tail,
                    short_first_groups=cutoff if score > 0 else 0, admission_gain_ms=benefit,
                    continuous_median_wait_steps=wait, latency_gain_ms=latency, paired_samples=pairs,
                    replay_weight=weight, decision_score_ms=score,
                    fixed_steps=fixed, continuous_steps=continuous, expected_refills=refills,
                    step_ms=self.step_ms, refill_ms=self.refill_ms, predicted_savings_ms=saved,
                    fixed_replay_ms=fixed_ms, continuous_replay_ms=continuous_ms,
                    replay_sources=sources, expected_tokens=tokens, history_size=len(self._chat_stops if chat else self.stops))

        if self.predict_static and caps:
            _select_policy(plan, groups, batches, caps, width, scenarios, costs, chunked)
        return plan

    def observe_prefill(self, predicted, actual):
        if predicted > 0 and actual > 0:
            # Limit the influence of one interrupted or cache-thrashing run.
            ratio = max(.25, min(4, actual / predicted))
            self.prefill_unit_ms *= .5 + .5 * ratio

    def observe(self, outputs, caps, decode_ms, steps, profile=None, *, prompts=None,
                eos_enabled=True, checks=()):
        observations = [len(seq) if len(seq) < cap else None
                        for seq, cap in zip(outputs, caps, strict=True)]
        if self.request_aware and prompts is not None and _chat_like(prompts, caps):
            if eos_enabled:
                self._chat_stops.extend(observations)
        else:
            self.stops.extend(observations)
        if self.request_aware and self.replay_aware:
            self._long_checks.extend((n, flags) for cap, (n, flags) in zip(caps, checks)
                                     if cap >= 64 and n)
        if steps and decode_ms > 0:
            self.step_ms = 0.75 * self.step_ms + 0.25 * decode_ms / steps
        if profile:
            self.refill_ms = mean(row["merge_ms"] for row in profile)
