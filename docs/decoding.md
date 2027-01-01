# Speculative decoding and profiling

[FluxInfer](../README.md) · [Roadmap](../ROADMAP.md) · [Reproduction guide](benchmarks.md)

Run commands from the repository root.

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

The [optional integration check](../examples/check_layer.py) requires [QuantForge](https://github.com/kamaalg/QuantForge) installed in the same environment. Run `python examples/check_layer.py --model "$DRAFT"` to compare the two projection paths on real activations.

For the [Metal test suite](../examples/test_metal.command), run `bash examples/test_metal.command` from a local macOS session. It finds the Python environment and the 360M checkpoint in this repository or its parent. It verifies a GPU matrix multiplication, runs the tests, and then checks two 48-request queues. Each invocation creates a new directory under `results/metal-run-*` for its log and reports.

The runner uses `--continuous --diagnose --inspect-scores` to keep testing independent backends after a token mismatch. It records the first differing token per affected request, discards all timings for that backend, writes a `.diagnostic.json` report and exits with a failure status. By default the CLI stops at the first mismatch.

`--inspect-scores` implies `--diagnose`. After all measured runs it replays each failing queue with a fresh prefix pool, then regenerates affected requests individually without prefix reuse. It reports the selected token, strongest alternative and score gap only when both histories through the mismatch reproduce. MLX-LM exposes log probabilities and FluxInfer exposes raw logits. Compare the gaps within each prediction. Absolute scores use different scales. A small gap can indicate a rounding-sensitive choice, but every differing ID still fails validation. See the [optimization priorities](../ROADMAP.md) for follow-up experiments.

## Guarded decoding

The `guarded` mode compares expected time per committed token against the profiled single-token cost. It requires at least 20% estimated savings to start or continue speculation. This heuristic reserves time for uncertain acceptance and replay. If ordinary decoding wins while the cache has only sequential entries, the decoder commits to a pipelined greedy tail. It launches one GPU step ahead of the host and trims that extra step on early EOS. It can miss later opportunities to draft.

After a speculative pass the near-tie checks stay active. Guarded mode queues up to 16 single-token replay calls before reading their predictions together. It still checks each replayed ID, including across chunk boundaries. The comparison mode `calibrated` keeps the earlier per-token synchronization.

### Run and reuse a profile

After setup, run the following from the repository root.

```sh
for dtype in checkpoint fp16; do
  python -m fluxinfer --model "$TARGET" --draft "$DRAFT" --depth 4 --tokens 32 \
    --mode guarded --precision "$dtype" --extended --repeats 3 --benchmark \
    --profile-cache ".models/$dtype-profile.json" > "$dtype-guarded.json"
done
python examples/summarize.py checkpoint-guarded.json fp16-guarded.json
```

A missing profile file is created once. Reuse checks device name, MLX versions, target and draft arguments, target precision and depth. Choose a new path when replacing weights in place or changing thermal or power conditions. The file stores timing data and local model arguments, so keep it outside version control.

### Paired M3 Pro measurements

Each row sums the per-prompt medians from 12 short prompts with up to 32 generated tokens. Native, calibrated and guarded paths rotate their order, with one warm-up and three timed runs each. The target is SmolLM2 360M Instruct and the draft is SmolLM2 135M Instruct 8-bit. All 216 timed outputs across both precisions, including the native runs, matched the corresponding reference IDs.

| Precision | Native | Calibrated | Guarded | Reduction vs calibrated | First calibration |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BF16](../results/guarded-m3-pro.json) | 3,137 ms | 4,112 ms | 3,037 ms | 26.1% | 1,051 ms |
| [FP16](../results/guarded-fp16-m3-pro.json) | 2,806 ms | 2,834 ms | 2,660 ms | 6.1% | 1,039 ms |

Guarded decoding beat native latency on 7 of 12 prompts in each precision. The totals include prefill and replay but exclude model loading, tokenization and calibration. Including a fresh calibration would erase the gain over native on this short workload. The measured profiles led guarded mode to skip neural drafting entirely. These gains came from prompt lookup and the greedy pipeline. The FP16 code prompt still cost 385 ms versus 236 ms for native after a 22-token replay.

## How it works

1. Index each three-token sequence in the prompt and committed output. If the current suffix has appeared before, propose its most recent continuation. Repeated patterns can overlap.
2. Choose a draft length up to eight by default. The fixed policy always requests the cap. The adaptive policy uses four fuzzy rules over recent acceptance and measured time per committed token. A slowdown above 10% triggers four ordinary decoding rounds before another probe.
3. Evaluate the last committed token and the proposal together. Accept only the exact matching prefix of greedy target predictions, emit the next target token and trim unused cache entries. The cache always ends one token behind the committed sequence.

In `neural` mode, the [draft model](../fluxinfer/draft.py) proposes a fixed number of tokens per round. The draft cache stores inputs through the penultimate proposal. After a rejection, the decoder rewinds both caches independently. After a fully accepted round, the drafter consumes the final proposal and bonus token on its next use.

In `hybrid` mode, lookup gets first priority. After timing two ordinary target steps, the engine can try neural drafting on a lookup miss. The policy includes draft catch-up in the cost. Two consecutive neural probes above 110% of the running single-token cost per committed token disable neural drafting for the request. These thresholds are experimental. Traces show the source, catch-up length, accepted tokens and rollback lengths.

The source is split into [policy](../fluxinfer/policy.py), [verification and rollback](../fluxinfer/engine.py) and [benchmark](../fluxinfer/__main__.py).

## Calibrated decoding

The [hardware profiler](../fluxinfer/profile.py) measures target verification, neural proposal and draft cache catch-up latency on a fixed 32-token prefix. It records the median of seven synchronized trials per shape after warm-up. Catch-up gaps are 1, 2, 8, 32 and 128 tokens. The [policy](../fluxinfer/policy.py) avoids neural drafting when the gap exceeds the measured range.

Each step compares ordinary decoding, a matching prompt continuation and neural drafting. For draft length *k* and conditional acceptance probability *p*, the expected committed length is 1 + *p* + … + *p*ᵏ. The policy divides measured cost by that length, estimates catch-up overhead from the next larger gap bucket and chooses the cheapest option per token. Each source has a separate acceptance estimate. Only matches and the first rejection update it.

### Numerical checks

On the JSON prompt, two BF16 scores tied at 17.125 during sequential generation. Batched verification separated them by 0.125 and changed token index 8. The engine now checks for a close second candidate through the committed prefix. It rewinds to the first speculative step, replays that suffix in single-token order and stays sequential for the rest of the request. The fallback raises if any earlier committed prediction changes during replay. The absolute margin is 0.25 for BF16 and 0.03125 for FP16, two increments near a logit of 16. This heuristic can miss discrepancies. The benchmark independently checks all output IDs against native generation and stops on a mismatch.

### Reproduce the comparison

```sh
for dtype in checkpoint fp16; do
  python -m fluxinfer --model "$TARGET" --draft "$DRAFT" --depth 4 --tokens 32 \
    --repeats 4 --mode calibrated --precision "$dtype" --extended --benchmark > "$dtype.json"
done
python examples/summarize.py checkpoint.json fp16.json
```

Each run uses 12 prompts, four modes, one warm-up and four timed repetitions per mode in rotating order. The target is SmolLM2 360M Instruct. Casting the target can change predictions, so comparisons use a separate native reference at each precision. The 8-bit draft stays unchanged. Each total sums the 12 request medians including prefill and replay. Model loading, tokenization and one-time calibration are excluded. Speedup divides the native total by the calibrated total. The cost model omits the cost of future replays.

### Earlier v0.3 M3 Pro results

| Target | Calibration | Native | Fixed lookup | Hybrid | Calibrated | Calibrated wins vs native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [BF16](../results/calibrated-m3-pro.json) | 1,094 ms | 2,815 ms | 3,510 ms | 3,868 ms | 3,793 ms | 1/12 |
| [FP16](../results/calibrated-fp16-m3-pro.json) | 1,261 ms | 2,765 ms | 2,806 ms | 2,936 ms | 3,192 ms | 5/12 |

Across both runs, every timed completion matched its native reference (384 total including native). Calibrated FP16 was 3.02× as fast on repetition and 2.63× on copying. It took 15.4% longer overall. Six FP16 prompts required replay, compared with eleven for BF16. On the recipe prompt it replayed 29 tokens, taking 511.5 ms against 231.6 ms for native. Avoiding late, expensive replay is an open optimization problem. Twelve short prompts cannot establish performance on production workloads.

## Historical measurements

The following results predate near-tie replay. They use the v0.2 implementation at [b144337](https://github.com/kamaalg/FluxInfer/commit/b144337) and exclude the new checks.

### Two-model benchmark on M3 Pro

The [six-mode comparison](../results/hybrid-m3-pro.json) uses SmolLM2 360M Instruct as the target and SmolLM2 135M Instruct 8-bit as the draft. Each run generates up to 32 tokens with maximum draft depth four. Timings are median milliseconds across six measured passes after warm-up, rotating the starting mode. They include prefill, draft catch-up, decoding and synchronization. Loading and tokenization are excluded.

| Prompt | Tokens | Native MLX-LM | Greedy | Fixed lookup | Adaptive lookup | Neural | Hybrid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repetition | 32 | 260.7 | 299.4 | **87.9** | 105.3 | 192.1 | 102.7 |
| Python | 32 | 256.3 | 283.5 | 262.0 | 271.3 | 280.8 | **216.6** |
| Prose | 32 | 255.3 | 283.5 | 275.1 | 275.7 | **224.1** | 245.2 |
| Copy | 19 | 155.9 | 176.6 | **57.5** | 74.1 | 119.8 | 73.3 |

All 144 timed completions matched the reference token IDs. Hybrid ran zero neural rounds for repetition and copying. It used six to eight neural rounds on code and prose. Its median beat native generation on these four prompts, but it only won the six-way comparison on Python. The small prose difference needs more evidence. These prompts are a smoke test, not an estimate of typical speedup.

### Single-model M3 Pro smoke test

Median milliseconds for 64 generated tokens using SmolLM2 135M Instruct 8-bit. Lower is better.

| Raw prompt | Native MLX-LM | FluxInfer greedy | Fixed lookup | Adaptive lookup |
| --- | ---: | ---: | ---: | ---: |
| Repeated A B C | 234.7 | 265.5 | **57.3** | 76.4 |
| Python completion | **225.8** | 247.7 | 282.3 | 377.9 |
| Prose completion | **229.1** | 242.2 | 278.3 | 429.9 |
| Sentence copying | 236.4 | 267.8 | 199.0 | **187.8** |

[Raw measurements](../results/m3-pro.json) include prompt text, native output IDs, proposals, acceptance and rollback counts. Each path ran once for warm-up and four times with rotating order. Wall time includes prefill and decoding with synchronization at request boundaries. Model loading and tokenization are excluded. The benchmark fails on any token mismatch. All recorded runs agreed.

This sample is small and noisy. The prose case made no proposals and still regressed. The synchronous Python loop and runtime variability need profiling before attributing the gap to policy overhead. Greedy agreement on these prompts does not guarantee identical floating-point decisions for every model. Sampling remains future work.
