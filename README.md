# FluxInfer

A single-request greedy decoder for MLX-LM models with trimmable KV caches. Run `make flux` from the workspace root to reproduce the four-prompt smoke benchmark. For a raw completion use `fluxinfer --model PATH --prompt TEXT --mode adaptive --trace` with the environment activated.

## How it works

1. Index each three-token sequence in the prompt and committed output. If the current suffix has appeared before, propose its most recent continuation. Repeated patterns can overlap.
2. Choose a draft length up to eight by default. The fixed policy always requests the cap. The adaptive policy uses four fuzzy rules over recent acceptance and measured time per committed token. A slowdown above 10% triggers four ordinary decoding rounds before another probe.
3. Evaluate the last committed token and the proposal together. Accept only the exact matching prefix of greedy target predictions, emit the next target token and trim unused cache entries. The cache always ends one token behind the committed sequence.

The source is split into [policy](fluxinfer/policy.py), [verification and rollback](fluxinfer/engine.py) and [benchmark](fluxinfer/__main__.py).

## M3 Pro smoke test

Median milliseconds for 64 generated tokens using SmolLM2 135M Instruct 8-bit. Lower is better.

| Raw prompt | Native MLX-LM | FluxInfer greedy | Fixed lookup | Adaptive lookup |
| --- | ---: | ---: | ---: | ---: |
| Repeated A B C | 234.7 | 265.5 | **57.3** | 76.4 |
| Python completion | **225.8** | 247.7 | 282.3 | 377.9 |
| Prose completion | **229.1** | 242.2 | 278.3 | 429.9 |
| Sentence copying | 236.4 | 267.8 | 199.0 | **187.8** |

[Raw measurements](results/m3-pro.json) include prompt text, native output IDs, proposals, acceptance and rollback counts. Each path ran once for warm-up and four times with rotating order. Wall time includes prefill and decoding with synchronization at request boundaries. Model loading and tokenization are excluded. The benchmark fails on any token mismatch. All recorded runs agreed.

This sample is small and noisy. The prose case made no proposals and still regressed. The synchronous Python loop and runtime variability need profiling before attributing the gap to policy overhead. Greedy agreement on these prompts does not guarantee identical floating-point decisions for every model. Neural drafting, sampling, continuous batching and calibrated hardware profiles remain future work.
