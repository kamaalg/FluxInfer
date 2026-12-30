"""Request-local KV forks from a reusable, block-aligned prompt."""
import mlx.core as mx
from mlx_lm.models.cache import KVCache, make_prompt_cache


BLOCK = 512


def prefill(model, cache, prompt, start, end):
    for pos in range(start, end, BLOCK):
        chunk = prompt[pos:min(pos+BLOCK, end)]
        model(mx.array([chunk]), cache=cache)
        mx.eval([layer.state for layer in cache])


class PrefixCache:
    """Keep one explicit prefix for one immutable model and one trust domain.

    Store complete blocks only so hits use the same forward-pass shapes as
    uncached prefill. Forked arrays must never mutate the original snapshot.
    """

    def __init__(self, model, tokens):
        size = len(tokens) // BLOCK * BLOCK
        if not size:
            raise ValueError(f"Provide at least {BLOCK} prefix tokens")
        self._model = model
        self._tokens = tuple(tokens[:size])
        layers = make_prompt_cache(model)
        if not layers or any(type(layer) is not KVCache for layer in layers):
            raise ValueError("Prefix reuse requires standard MLX KVCache layers")
        prefill(model, layers, self._tokens, 0, size)
        self._layers = layers

    @property
    def nbytes(self):
        return sum(layer.nbytes for layer in self._layers)

    def fork(self, model, prompt):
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
