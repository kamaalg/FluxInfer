"""Prompt matching and a request-local fuzzy controller."""


class PromptIndex:
    """Map a suffix to its latest earlier continuation, including overlaps."""

    def __init__(self, prompt, order=3):
        if order < 1:
            raise ValueError("order must be positive")
        self.order = order
        self.latest = {}
        self.history = []
        self.extend(prompt)

    def extend(self, tokens):
        for token in tokens:
            if len(self.history) >= self.order:
                self.latest[tuple(self.history[-self.order:])] = len(self.history)
            self.history.append(token)

    def propose(self, count):
        start = self.latest.get(tuple(self.history[-self.order:]))
        if start is None or count <= 0:
            return []
        # For overlapping matches, repeat the period already observed.
        period = len(self.history) - start
        return [self.history[start + i % period] for i in range(count)]


class Controller:
    """Sugeno-style rules over acceptance and measured time per committed token."""

    def __init__(self, limit):
        self.limit = limit
        self.acceptance = 0.5
        self.single = self.spec = None
        self.cooldown = 0

    def depth(self):
        if self.cooldown:
            self.cooldown -= 1
            return 0
        gain = self.single / self.spec if self.single and self.spec else 1.0
        # Linear membership in "fast" from 0.75x through 1.5x.
        fast = min(1.0, max(0.0, (gain - 0.75) / 0.75))
        good = self.acceptance
        # Four zero-order consequents: poor/slow, poor/fast, good/slow, good/fast.
        fraction = ((1-good) * fast * 0.25 + good * (1-fast) * 0.5 + good * fast)
        return max(1, round(self.limit * fraction))

    def observe(self, drafted, accepted, elapsed_ns):
        if not drafted:
            self.single = elapsed_ns if self.single is None else 0.8*self.single + 0.2*elapsed_ns
            return
        cost = elapsed_ns / (1 + accepted)
        self.spec = cost if self.spec is None else 0.6*self.spec + 0.4*cost
        self.acceptance = 0.5*self.acceptance + 0.5*accepted/drafted
        if self.single and self.spec > self.single * 1.1:
            self.cooldown = 4
            self.spec = None  # Probe again after four ordinary steps.


class NeuralPolicy:
    """Compare complete draft rounds against timed single-token steps.

    Require two baseline observations, then probe. After two unprofitable
    rounds, retire the neural model for this request. Lookup stays available.
    """

    def __init__(self, depth):
        self.controller = Controller(depth)
        self.singles = 0
        self.losses = 0

    def depth(self):
        if self.singles < 2 or self.losses >= 2:
            return 0
        return self.controller.depth()

    def observe(self, drafted, accepted, elapsed_ns):
        if not drafted:
            self.singles += 1
        elif elapsed_ns / (accepted + 1) > 1.1 * self.controller.single:
            self.losses += 1
        else:
            self.losses = 0
        self.controller.observe(drafted, accepted, elapsed_ns)


class CostPolicy:
    """Minimize predicted nanoseconds per committed token, including catch-up."""

    def __init__(self, profile):
        self.profile = profile
        # Beta priors for conditional prefix acceptance, separate per source.
        self.counts = {"lookup": [4, 1], "neural": [3, 1]}

    def choose(self, limit, has_match, gap):
        p = self.profile
        best = (p["verify_ns"][0], "greedy", 0)
        for source, (successes, failures) in self.counts.items():
            extra = 0
            if source == "lookup":
                if not has_match:
                    continue
            else:
                # Do not extrapolate past the calibrated catch-up range.
                bucket = next((i for i, size in enumerate(p["gaps"]) if gap <= size), None)
                if bucket is None:
                    continue
                extra = max(0, p["catch_up_ns"][bucket] - p["catch_up_ns"][0])
            probability = successes / (successes + failures)
            expected = 1.0  # Always commit at least one target prediction.
            for k in range(1, min(limit+1, len(p["verify_ns"]))):
                expected += probability**k
                elapsed = p["verify_ns"][k] + extra
                if source == "neural":
                    elapsed += p["draft_ns"][k]
                if elapsed / expected < best[0]:
                    best = (elapsed / expected, source, k)
        return best

    def observe(self, source, drafted, accepted):
        if drafted:
            self.counts[source][0] += accepted
            # Beyond the first mismatch the history changes. Later guesses
            # are unobserved rather than additional failed trials.
            self.counts[source][1] += int(accepted < drafted)


class GuardedPolicy(CostPolicy):
    """Reserve 20% of ordinary latency for verification and replay risk."""

    def choose(self, limit, has_match, gap):
        cost, source, depth = super().choose(limit, has_match, gap)
        ordinary = self.profile["verify_ns"][0]
        if cost > 0.8 * ordinary:
            return ordinary, "greedy", 0
        return cost, source, depth
