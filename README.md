# FluxInfer

A greedy MLX-LM decoder that switches between prompt lookup, a smaller neural model and ordinary target decoding. Each request owns its caches. Speculative modes require trimmable caches.

## Run on Apple Silicon

Use Python 3.13 with Metal access. This repository runs independently. Model downloads total about 870 MB. The smaller model alone is enough to run the prompt lookup benchmark.

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements-lock.txt
uv pip install --no-deps .
python -m pytest -q
DRAFT=.models/SmolLM2-135M-Instruct-8bit
TARGET=.models/SmolLM2-360M-Instruct
hf download mlx-community/SmolLM2-135M-Instruct-8bit --revision 0f0d9b8218915bc34d401e1a340b8c049d300d5e --local-dir "$DRAFT"
hf download mlx-community/SmolLM2-360M-Instruct --revision 5d5e6fee5beb5d4d4d85e2203ef23e1230a9aac7 --local-dir "$TARGET"
python -m fluxinfer --model "$DRAFT" --benchmark
python -m fluxinfer --model "$TARGET" --draft "$DRAFT" --mode hybrid --prompt "def square(x):" --tokens 32 --trace
python -m fluxinfer --model "$TARGET" --draft "$DRAFT" --depth 4 --tokens 32 --repeats 6 --benchmark
```

The [optional integration check](examples/check_layer.py) requires QuantForge installed in the same environment. Run `python examples/check_layer.py --model "$DRAFT"` to compare the two projection paths on real activations.

## How it works

1. Index each three-token sequence in the prompt and committed output. If the current suffix has appeared before, propose its most recent continuation. Repeated patterns can overlap.
2. Choose a draft length up to eight by default. The fixed policy always requests the cap. The adaptive policy uses four fuzzy rules over recent acceptance and measured time per committed token. A slowdown above 10% triggers four ordinary decoding rounds before another probe.
3. Evaluate the last committed token and the proposal together. Accept only the exact matching prefix of greedy target predictions, emit the next target token and trim unused cache entries. The cache always ends one token behind the committed sequence.

In `neural` mode, the [draft model](fluxinfer/draft.py) proposes a fixed number of tokens per round. The draft cache stores inputs through the penultimate proposal. After a rejection, the decoder rewinds both caches independently. After a fully accepted round, the drafter consumes the final proposal and bonus token on its next use.

In `hybrid` mode, lookup gets first priority. After timing two ordinary target steps, the engine can try neural drafting on a lookup miss. The policy includes draft catch-up in the cost. Two consecutive neural probes above 110% of the running single-token cost per committed token disable neural drafting for the request. These thresholds are experimental. Traces show the source, catch-up length, accepted tokens and rollback lengths.

The source is split into [policy](fluxinfer/policy.py), [verification and rollback](fluxinfer/engine.py) and [benchmark](fluxinfer/__main__.py).

## Two-model benchmark on M3 Pro

The [six-mode comparison](results/hybrid-m3-pro.json) uses SmolLM2 360M Instruct as the target and SmolLM2 135M Instruct 8-bit as the draft. Each run generates up to 32 tokens with maximum draft depth four. Timings are median milliseconds across six measured passes after warm-up, rotating the starting mode. They include prefill, draft catch-up, decoding and synchronization. Loading and tokenization are excluded.

| Prompt | Tokens | Native MLX-LM | Greedy | Fixed lookup | Adaptive lookup | Neural | Hybrid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repetition | 32 | 260.7 | 299.4 | **87.9** | 105.3 | 192.1 | 102.7 |
| Python | 32 | 256.3 | 283.5 | 262.0 | 271.3 | 280.8 | **216.6** |
| Prose | 32 | 255.3 | 283.5 | 275.1 | 275.7 | **224.1** | 245.2 |
| Copy | 19 | 155.9 | 176.6 | **57.5** | 74.1 | 119.8 | 73.3 |

All 144 timed completions matched the reference token IDs. Hybrid ran zero neural rounds for repetition and copying. It used six to eight neural rounds on code and prose. Its median beat native generation on these four prompts, but it only won the six-way comparison on Python. The small prose difference needs more evidence. These prompts are a smoke test, not an estimate of typical speedup.

## Single-model M3 Pro smoke test

Median milliseconds for 64 generated tokens using SmolLM2 135M Instruct 8-bit. Lower is better.

| Raw prompt | Native MLX-LM | FluxInfer greedy | Fixed lookup | Adaptive lookup |
| --- | ---: | ---: | ---: | ---: |
| Repeated A B C | 234.7 | 265.5 | **57.3** | 76.4 |
| Python completion | **225.8** | 247.7 | 282.3 | 377.9 |
| Prose completion | **229.1** | 242.2 | 278.3 | 429.9 |
| Sentence copying | 236.4 | 267.8 | 199.0 | **187.8** |

[Raw measurements](results/m3-pro.json) include prompt text, native output IDs, proposals, acceptance and rollback counts. Each path ran once for warm-up and four times with rotating order. Wall time includes prefill and decoding with synchronization at request boundaries. Model loading and tokenization are excluded. The benchmark fails on any token mismatch. All recorded runs agreed.

This sample is small and noisy. The prose case made no proposals and still regressed. The synchronous Python loop and runtime variability need profiling before attributing the gap to policy overhead. Greedy agreement on these prompts does not guarantee identical floating-point decisions for every model. Sampling, continuous batching and offline hardware profiles remain future work.
