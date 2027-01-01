"""Exercise the layer-ordered verifier on small FP16 Llama and Qwen2 models."""
import mlx.core as mx
from mlx_lm.models import llama, qwen2
import pytest

from fluxinfer.batched import prepare, _replay
from fluxinfer.engine import pipelined_tail
from fluxinfer.prefix import BLOCK, PrefixPool
from fluxinfer.replay import verify_prefix


@pytest.fixture(params=[llama, qwen2], ids=["llama", "qwen2"])
def pool(request):
    family = request.param
    mx.random.seed(42)
    model = family.Model(family.ModelArgs(
        model_type=family.__name__.split(".")[-1], hidden_size=128, num_hidden_layers=2, intermediate_size=256,
        num_attention_heads=2, num_key_value_heads=1, rms_norm_eps=1e-5, vocab_size=64, tie_word_embeddings=True,
    ))
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    return PrefixPool(model, BLOCK, 1)


@pytest.mark.parametrize("error", [None, 0, 3, 7, 8, 15, 16, 18])
def test_replay_restores_precise_history_and_next_token(pool, error):
    # Cross the 256-token allocation boundary during the first window.
    prompt = list(range(63)) * 4
    count = 19
    original = prepare(pool, [prompt])[0]
    expected = pipelined_tail(pool.model, original, prompt[-1], count + 3, ())
    candidate = expected[:count]
    if error is not None:
        candidate[error] = (candidate[error] + 1) % 64
    layers = prepare(pool, [prompt])[0]
    verified, dropped = verify_prefix(pool.model, layers, prompt[-1], candidate, ())
    end = count if error is None else error + 1
    assert verified == expected[:end]
    assert dropped == (0 if error is None else min(count, (error // 8 + 1) * 8) - end)
    assert all(layer.size() == len(prompt) - 1 + end for layer in layers)
    tail = pipelined_tail(pool.model, layers, verified[-1], len(expected) - end, ())
    assert verified + tail == expected
    for layer, reference in zip(layers, original, strict=True):
        for actual, target in zip(layer.keys_and_values(), reference.keys_and_values(), strict=True):
            assert mx.array_equal(actual, target).item()


def test_replay_corrected_eos_drops_invalid_window(pool):
    prompt = [1, 2, 3]
    layers = prepare(pool, [prompt])[0]
    first = pipelined_tail(pool.model, layers, prompt[-1], 1, ())[0]
    outputs = [[(first + 1) % 64] * 12]
    metrics = {}
    _replay(pool, [prompt], outputs, [12], {first}, {0: 12}, metrics)
    assert outputs == [[first]]
    assert metrics["replayed_tokens"] == 1
    assert metrics["discarded_replay_tokens"] == 7
