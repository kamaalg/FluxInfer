"""Verify candidate tokens with single-row, single-token attention."""
import mlx.core as mx
from mlx_lm.models import llama, qwen2
from mlx_lm.models.cache import trim_prompt_cache

from .engine import pipelined_tail


def _layer_predictions(model, layers, tokens):
    """Run a window in layer order so adjacent calls can reuse the same weights."""
    body = model.model
    states = [body.embed_tokens(mx.array([[token]])) for token in tokens]
    for block, cache in zip(body.layers, layers, strict=True):
        # Preserve the order of KV updates within every layer. Each query
        # sees only the history through its own token, so no mask is needed.
        states = [block(h, mask=None, cache=cache) for h in states]
        mx.async_eval(states)
    return mx.stack([mx.argmax(body.embed_tokens.as_linear(body.norm(h)))
                     for h in states]).tolist()


def verify_prefix(model, layers, last, candidate, eos):
    """Return serial IDs through the first mismatch and the discarded work."""
    # Only use full-attention forwards whose serial single-token pass
    # is embed -> local blocks -> norm -> tied output projection.
    supported = ((type(model) is llama.Model and type(model.model) is llama.LlamaModel)
                 or (type(model) is qwen2.Model and type(model.model) is qwen2.Qwen2Model
                     and model.model.pipeline_size == 1))
    if (len(candidate) < 4 or not supported
            or not model.args.tie_word_embeddings
            or getattr(model.model, "swa_idx", None) is not None
            or model.model.embed_tokens.weight.dtype != mx.float16):
        return pipelined_tail(model, layers, last, len(candidate), eos), 0

    verified = []
    for start in range(0, len(candidate), 8):
        window = candidate[start:start+8]
        predictions = _layer_predictions(model, layers, [last, *window[:-1]])
        for pos, (actual, proposed) in enumerate(zip(predictions, window, strict=True)):
            verified.append(actual)
            if actual != proposed:
                # Later inputs used a rejected token. Drop those entries
                # before continuing greedily from the corrected prediction.
                discard = len(window) - pos - 1
                if discard and trim_prompt_cache(layers, discard) != discard:
                    raise RuntimeError("Could not discard invalid replay history")
                return verified, discard
        last = verified[-1]
    return verified, 0
