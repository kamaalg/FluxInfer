"""Exercise QuantForge inside one SmolLM2 projection during FluxInfer generation."""
import argparse
import json

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

from fluxinfer.engine import decode
from quantforge.metal import MetalMatrix
from quantforge.packing import PackedMatrix


class CheckedProjection(nn.Module):
    """Compare against the native path on real activations. Never use for timing."""

    def __init__(self, original):
        super().__init__()
        if original.mode != "affine" or original.bits not in (4, 8) or "bias" in original:
            raise ValueError("Expected a bias-free affine INT4 or INT8 layer")
        self.original = original
        self.kernel = MetalMatrix(PackedMatrix(
            original.weight, original.scales, original.biases,
            original.bits, original.group_size,
        ))
        self.errors = []

    def __call__(self, x):
        reference = self.original(x)
        if x.size != self.kernel.cols:  # Prefill and multi-token verification
            return reference
        y = self.kernel(x.reshape(-1)).reshape(reference.shape).astype(reference.dtype)
        norm = mx.linalg.norm(reference.astype(mx.float32))
        error = mx.linalg.norm(y.astype(mx.float32) - reference.astype(mx.float32))
        self.errors.append((error / mx.maximum(norm, 1e-12)).item())
        return y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=".models/SmolLM2-135M-Instruct-8bit")
    args = parser.parse_args()
    model, tokenizer = load(args.model)
    prompt = tokenizer.encode("def square(x):\n    return x * x\n\ndef cube(x):\n    return")
    baseline, _ = decode(model, prompt, 64, tokenizer.eos_token_ids, "greedy")
    layer = model.model.layers[0].mlp
    checked = CheckedProjection(layer.down_proj)
    layer.down_proj = checked
    tokens, trace = decode(model, prompt, 64, tokenizer.eos_token_ids)
    if not checked.errors or not max(checked.errors) < 0.01 or tokens != baseline:
        raise RuntimeError(f"Layer check failed: errors={checked.errors}, match={tokens == baseline}")
    print(json.dumps({
        "model": args.model, "layer": "model.layers.0.mlp.down_proj",
        "kernel_calls": len(checked.errors), "bits": checked.original.bits,
        "max_relative_l2_vs_mlx": max(checked.errors),
        "tokens": len(tokens), "greedy_match": True,
        "verification_rounds": sum(t["drafted"] > 0 for t in trace),
    }, indent=2))


if __name__ == "__main__":
    main()
