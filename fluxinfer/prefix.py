"""Request-local KV forks from a reusable, block-aligned prompt."""
from collections import OrderedDict


BLOCK = 512


def finish(steps):
    """Drain a resumable prefill, returning its final cache or snapshot."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def prefill(model, cache, prompt, start, end):
    finish(prefill_steps(model, cache, prompt, start, end))


def prefill_steps(model, cache, prompt, start, end):
    import mlx.core as mx

    for pos in range(start, end, BLOCK):
        chunk = prompt[pos:min(pos+BLOCK, end)]
        model(mx.array([chunk]), cache=cache)
        mx.eval([layer.state for layer in cache])
        yield len(chunk)


class PrefixCache:
    """Keep one explicit prefix for one immutable model and one trust domain.

    Store complete blocks only so hits use the same forward-pass shapes as
    uncached prefill. Forked arrays must never mutate the original snapshot.
    """

    def __init__(self, model, tokens):
        finish(self._build(model, tokens))

    @classmethod
    def build_steps(cls, model, tokens):
        snapshot = cls.__new__(cls)
        yield from snapshot._build(model, tokens)
        return snapshot

    def _build(self, model, tokens):
        from mlx_lm.models.cache import KVCache, make_prompt_cache

        size = len(tokens) // BLOCK * BLOCK
        if not size:
            raise ValueError(f"Provide at least {BLOCK} prefix tokens")
        self._model = model
        self._tokens = tuple(tokens[:size])
        layers = make_prompt_cache(model)
        if not layers or any(type(layer) is not KVCache for layer in layers):
            raise ValueError("Prefix reuse requires standard MLX KVCache layers")
        yield from prefill_steps(model, layers, self._tokens, 0, size)
        self._layers = layers

    @property
    def nbytes(self):
        return sum(layer.nbytes for layer in self._layers)

    def fork(self, model, prompt):
        from mlx_lm.models.cache import make_prompt_cache

        if model is not self._model:
            raise ValueError("Prefix belongs to a different model instance")
        # Leave the final input token for the first prediction.
        cap = min(len(self._tokens), len(prompt)-1)
        hit = 0
        while hit + BLOCK <= cap:
            end = hit + BLOCK
            if tuple(prompt[hit:end]) != self._tokens[hit:end]:
                break
            hit = end
        layers = make_prompt_cache(model)
        if hit:
            # A full block ends at a KVCache allocation boundary. The first
            # append grows each private layer, leaving the shared views intact.
            for layer, saved in zip(layers, self._layers, strict=True):
                layer.state = (saved.keys[:, :, :hit, :], saved.values[:, :, :hit, :], hit)
        return layers, hit


class PrefixPool:
    """A byte-limited LRU of exact, fixed-length document prefixes.

    Keep one instance per immutable model and trust domain. The limit covers
    resident KV tensors. It excludes live request buffers and construction.
    """

    def __init__(self, model, length, max_bytes):
        if length < BLOCK or length % BLOCK or max_bytes < 1:
            raise ValueError("Use a positive byte budget and whole prefix blocks")
        self.model = model
        self.length = length
        self.max_bytes = max_bytes
        self._entries = OrderedDict()
        self.nbytes = self.hits = self.misses = self.evictions = 0

    def key(self, prompt):
        if len(prompt) <= self.length:
            return None
        return tuple(prompt[:self.length])

    def resident(self, key):
        """Check availability without updating LRU order or hit counts."""
        return key in self._entries

    def next_eviction(self):
        """Oldest key if adding another same-size prefix would exceed the budget."""
        if self._entries:
            key = next(iter(self._entries))
            if self.nbytes + self._entries[key].nbytes > self.max_bytes:
                return key
        return None

    def touch(self, key):
        """Record recency now for a resident replay that will run later."""
        self._entries.move_to_end(key)

    def acquire(self, prompt):
        """Return a reusable snapshot or None if the request bypasses caching."""
        return finish(self.acquire_steps(prompt))

    def acquire_steps(self, prompt, *, refresh=True):
        """Publish a missed snapshot only once its final block is ready."""
        key = self.key(prompt)
        if key is None:
            return None
        snapshot = self._entries.get(key)
        if snapshot is not None:
            self.hits += 1
            if refresh:
                self.touch(key)
            return snapshot
        self.misses += 1
        snapshot = yield from PrefixCache.build_steps(self.model, key)
        # Recovery may have populated this entry while prefill was paused.
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key]
        if snapshot.nbytes > self.max_bytes:
            # Still use this prefill once rather than computing it twice.
            return snapshot
        while self.nbytes + snapshot.nbytes > self.max_bytes:
            _, old = self._entries.popitem(last=False)
            self.nbytes -= old.nbytes
            self.evictions += 1
        self._entries[key] = snapshot
        self.nbytes += snapshot.nbytes
        return snapshot

    def groups(self, prompts):
        """Group once by exact prefix, processing already-resident keys first."""
        groups = {}
        for i, prompt in enumerate(prompts):
            groups.setdefault(self.key(prompt), []).append(i)
        if not self._entries:
            yield from groups.values()
            return
        for _, group in sorted(groups.items(), key=lambda item: item[0] not in self._entries):
            yield group

    def order(self, prompts, *, limits=None, short_first_groups=0):
        """Prioritize short jobs in selected early documents and long jobs in the rest."""
        for j, group in enumerate(self.groups(prompts)):
            if limits is not None:
                group.sort(key=limits.__getitem__, reverse=j >= short_first_groups)
            yield from group
