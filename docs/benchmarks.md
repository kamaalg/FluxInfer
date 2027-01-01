# Milestone 4 benchmarks

[FluxInfer](../README.md) · [Roadmap](../ROADMAP.md) · [Frozen reports](../results/README.md)

## Reproduce the frozen suite

Use the [installation instructions](../README.md#run-a-queue) first. Run from the repository root in the activated environment. The full comparison needs three unquantized checkpoints, about 2 GB of weights in total. Use an idle Apple Silicon GPU and keep other benchmark jobs paused. All three reports used Python 3.13, MLX 0.32.5 and MLX-LM 0.32.2. The benchmark converts the models to FP16.

```sh
export TARGET=.models/SmolLM2-360M-Instruct
export SECOND=.models/SmolLM2-135M-Instruct
export QWEN=.models/Qwen2.5-0.5B-Instruct
hf download HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --include '*.json' '*.txt' 'model.safetensors' --local-dir "$SECOND"
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --include '*.json' '*.txt' 'model.safetensors' --local-dir "$QWEN"
mkdir -p runs
```

The suite uses seed 310719, one warm-up and three timed rounds by default. The comparison stops on a token mismatch. To check only the archived statistics, run `python -m examples.verify_release`.

## Separating scheduling from live replay

[The ablation benchmark](../examples/bench_ablation.py) runs ten configurations on the same eight queues as the selector experiment. All configurations retain the same FP16 guard. Pass `live_replay=False` to `decode_many` to disable prompt reuse during continuous verification, or `True` to enable it independently of scheduling. The default (`None`) enables it only with the selector. Fixed batching keeps its original verification path.

| Admission policy | Rebuild prompt KV when needed | Reuse live prompt KV when possible |
| --- | --- | --- |
| Continuous | `continuous` | `continuous_live` |
| Chunked continuous | `chunked` | `chunked_live` |
| Previous adaptive | `previous` | `previous_live` |
| Adaptive with selector | `schedule_only` | `adaptive` |

The other two configurations are fixed and compact. Compact supplies the matched memory control. The benchmark compares each output to independent serial generation, checks that the admission decisions match within each adaptive pair and rejects unexpected live replay in any control. Live replay includes the cost of verifying before a completed row leaves the batch. Rebuilding can instead defer some verification. The comparison measures this entire execution change.

The reference time is the lowest sum of queue medians among fixed, continuous and chunked without live reuse. The scheduling contribution is the difference between that time and `schedule_only`. The incremental replay contribution is the difference between `schedule_only` and `adaptive`. Both use the reference time as denominator, so their percentage points add to the combined time saved. `summary.vs_static` also reports the reverse order and the interaction. `summary.vs_previous` isolates the selector change relative to the prior adaptive scheduler. Negative values mean that change cost time.

Run each comparison separately on the same device with unquantized checkpoints. The Qwen2.5-0.5B-Instruct checkpoint is revision `7ae557604adf67be50417f59c2c2f167def9a775` of `Qwen/Qwen2.5-0.5B-Instruct`. Both model families use their own chat templates and tokenizers on the same source text. A cap of at least 64 defines a long request. Reported long p95 is the second slowest of 24 internal first predictions before later corrections.

```sh
python -m examples.bench_ablation --model "$TARGET" --output runs/ablation-360m.json
python -m examples.bench_ablation --model "$SECOND" --output runs/ablation-135m.json
python -m examples.bench_ablation --model "$QWEN" --output runs/ablation-qwen.json
python -m examples.report_long_first runs/ablation-qwen.json
```

### M3 Pro ablation results

One warm-up and three timed rounds per configuration used rotated order, fresh prefix pools and cold schedulers. The optional process gate retried nine overlapping control trials on 135M and none on the other models. Each column of contributions below uses the best original static time as its denominator. Rounding can change the sum by 0.01 points.

| FP16 model | Static time | Schedule only | Combined | Scheduling (pp) | Replay added (pp) | Time saved | Long p95 | Peak vs compact (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [SmolLM2-135M](../results/ablation-135m.json) | 9.893 s chunked | 9.359 s | 9.007 s | 5.40 | 3.56 | 8.96% | 171 ms | 848.7 vs 854.3 |
| [SmolLM2-360M](../results/ablation-360m.json) | 12.869 s continuous | 12.231 s | 11.618 s | 4.96 | 4.77 | 9.72% | 358 ms | 1,663.0 vs 1,692.0 |
| [Qwen2.5-0.5B](../results/ablation-qwen.json) | 17.660 s chunked | 16.037 s | 15.433 s | 9.19 | 3.42 | 12.61% | 253 ms | 1,621.0 vs 1,627.0 |

Enabling live replay directly on each winning static policy saved 2.75%, 4.88% and 4.24% respectively. The effect depends on which schedule issues the verification work. Against the previous adaptive policy, switching to the selector alone saved 0.41%, 0.05% and 2.23% respectively. The combined changes saved 4.15%, 5.06% and 5.91% against that control. On 135M the previous adaptive order with live replay was slightly faster than the selector with live replay (8.970 vs 9.007 s). The selector also increased Qwen long p95 versus that previous order with live replay (219 to 253 ms).

All 17,754 combined-path token IDs and all 177,540 timed IDs across the ten modes matched serial generation, including EOS. Qwen2 and SmolLM2's Llama implementation used the same layer-ordered verification algorithm for tied, local FP16 models. The workload shapes were reused from the selector experiment. These are architecture and component comparisons on a small offline suite, with eight distinct long requests per model. They do not establish a streaming latency guarantee or a speed advantage on arbitrary workloads.

## Predicting when adaptive scheduling beats static batching

Enable `AdaptiveScheduler(predict_static=True)` with `chunked_prefill=True` to compare the adaptive proposal with fixed, continuous and chunked continuous execution before decoding. This experiment builds on the default adaptive features. Disabling those features disables the selector. Explicit static calls and the previous opt-in scheduler retain their behavior.

The [selector](../fluxinfer/scheduling.py) simulates the static document order and the proposed order using the queue's caps and early-stop scenarios. Its estimates include prefix and suffix work, decode launches, refills and replay exposure. Shared replay costs cancel in the comparison. The staging estimate credits at most half a refill per available overlap and charges one tenth of a refill per waiting row. These are heuristic costs. The estimates are for ranking schedules, not calibrated wall times.

A predicted win requires savings above one decode step plus the standard deviation of the static decode lengths in milliseconds. Otherwise the scheduler chooses the cheapest static strategy, with an exception for long requests. If projected static first prediction exceeds 420 ms (20% headroom under 525 ms), the scheduler can keep a priority start or an earlier admission. The decision trace records `static_estimates_ms`, `adaptive_gain_ms`, `uncertainty_ms`, `predicts_win`, `latency_override` and `selected_policy`. The predictor has no access to reference outputs, measured times on the current queue or workload names.

Continuous execution under the selector also changes [FP16 replay](../fluxinfer/batched.py). Before the next refill it takes a view of the completed row's serial prefill through the penultimate prompt token. It records each physical start before decode because EOS lookahead can move the end past the final committed token. Verification starts from the last input token and the first append creates separate KV storage. It never trusts batched decode KV as serial history. The row view is consumed before the batch changes. A trusted handoff checkpoint still takes precedence. This avoids a second prefill, including for evicted documents. Check `live_replays` and `live_prompt_tokens` for how often the path runs. A static fallback uses the static admission order with bounded KV reserves and this replay optimization, so its runtime can differ from that of an unmodified static control.

Run [the comparison](../examples/bench_selector.py) with unquantized FP16 weights on the same machine. Each queue has one excluded warm-up and three timed rounds in rotating order. The six controls and treatments are fixed, continuous, chunked, compact, previous adaptive without selection, and selection with live replay. All use fresh prefix pools and cold scheduler history. Each run checks every ID against uncached greedy decoding. `summary.predictions` compares the forecast to the previous adaptive median versus the fastest static median per queue. The aggregate speed comparison uses the fastest single static strategy over the whole mix. These are separate measurements. Changes in aggregate time combine selection and replay effects.

```sh
python -m examples.bench_selector --model "$TARGET" --seed 310719 --output selector-360m.json
python -m examples.bench_selector --model "$SECOND" --seed 310719 --output selector-135m.json
python -m examples.report_long_first selector-360m.json
python -m examples.report_long_first selector-135m.json
```

### Selector results on M3 Pro

The eight new synthetic queues (seed 310719) include early and late reports, mixed and uniform output caps, private notes and short chat. Both models received identical input IDs. The benchmark used the optional process gate. Nine timed fixed-control attempts on 135M overlapped other jobs and were retried. No other timed comparisons needed retries.

| FP16 SmolLM2 | Selector | Fastest static | Time saved | Long p95 | Peak vs compact | Correct forecasts | Selector IDs matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [360M](../results/selector-360m.json) | 11.597 s | 12.883 s continuous | 9.98% | 356 ms | 1,663 vs 1,692 MiB | 6/8 | 5,418/5,418 |
| [135M](../results/selector-135m.json) | 8.823 s | 9.739 s chunked | 9.41% | 169 ms | 837.6 vs 857.7 MiB | 8/8 | 6,228/6,228 |

Over the previous adaptive control on this mix, time fell 4.97% on 360M and 4.10% on 135M. Peak MLX allocation matched the previous adaptive peak on 360M and was 0.19 MiB higher on 135M. Across all six modes, all 69,876 timed IDs matched serial generation. The selector reused 28,359 prompt positions on 360M and 34,797 on 135M during the three timed rounds. These counts include repeats.

Both models used the adaptive order for wind farms, trails, workshops and galleries. Reservoirs used a latency override. The other queues used fixed or chunked execution. On 360M the earlier adaptive control narrowly beat the fastest static median on terminals (0.82 ms) and conversation (6.00 ms), contrary to the forecasts. With three timed trials per mode, such small differences can change sign. The same shape-based predictions were used on both models.

Long p95 is the second slowest of 24 internal first predictions per model across eight distinct requests with caps of at least 64. It excludes later correction and does not describe queue-wide p95 or streaming delivery. The results apply to these queues and two sizes of the same model family. The selector remains opt-in. See the [matched ablation](#m3-pro-ablation-results) for separate scheduling and replay measurements.
