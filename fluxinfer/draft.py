"""Greedy neural proposals from an independent, lazily synchronized KV cache."""
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache, can_trim_prompt_cache, trim_prompt_cache


def check_tokenizers(target, draft):
    if target.get_vocab() != draft.get_vocab():
        raise ValueError("Draft and target must have the same token to ID mapping")


class Drafter:
    def __init__(self, model):
        self.model = model
        self.cache = make_prompt_cache(model)
        if not can_trim_prompt_cache(self.cache):
            raise ValueError("Neural drafting requires a trimmable draft cache")
        self.position = 0

    def propose(self, history, count):
        """Consume missing committed tokens, then generate count draft tokens."""
        if self.position >= len(history) or count < 1:
            raise ValueError("Drafting requires an uncached suffix and a positive count")
        while len(history) - self.position > 512:
            chunk = history[self.position:self.position + 512]
            self.model(mx.array([chunk]), cache=self.cache)
            mx.eval([layer.state for layer in self.cache])
            self.position += len(chunk)
        inputs = mx.array([history[self.position:]])
        guesses = []
        for _ in range(count):
            logits = self.model(inputs, cache=self.cache)
            inputs = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
            guesses.append(inputs)
        # Only inputs are cached. The final predicted token is still outstanding.
        self.position = len(history) + count - 1
        return mx.concatenate(guesses, axis=1)[0].tolist()

    def reconcile(self, committed_length):
        """Keep only the verified prefix, leaving at least the last token pending."""
        excess = self.position - (committed_length - 1)
        if excess > 0:
            if trim_prompt_cache(self.cache, excess) != excess:
                raise RuntimeError("Draft KV rollback failed")
            self.position -= excess
        return max(excess, 0)
