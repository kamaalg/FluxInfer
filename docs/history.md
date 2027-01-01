# Milestones 1–4 and experimental decisions

[FluxInfer](../README.md) · [Roadmap](../ROADMAP.md) · [Reproduction guide](benchmarks.md)

Run commands from the repository root.

### 1. Resolve FP16 token differences

**Passed on the two target workloads.** Both FluxInfer schedules matched all 26,496 checked token IDs across the [three short](../results/verified-short-m3-pro.json) and [four long](../results/verified-long-m3-pro.json) passes. The [full comparison](../results/deferred-replay-long-m3-pro.json) still caught upstream MLX-LM batching differences. Keep these failures visible and validate against the uncached serial path.

**Original failures.** The [short](../results/parity-short-m3-pro.json) and [long](../results/parity-long-m3-pro.json) baseline runs completed on Metal before the padded merge change. Every difference reproduced in untimed replay. In each case one execution tied and the other separated the top two scores by 0.015625.

| Shared tokens | FluxInfer fixed mismatches | FluxInfer continuous mismatches |
| ---: | --- | --- |
| 512 | None | Request 17 at token 3, request 22 at token 1 |
| 1,536 | Request 47 at token 29 | Request 2 at token 0, request 39 at token 19 |

**Diagnosis.** In the [shape checks](../results/fp16-shapes-m3-pro.json), all five prompts produced identical live key and value arrays with and without prefix reuse. Single-row decoding matched uncached serial MLX-LM. With no padding, request 2 selected token 788 at width one and 504 at width two. At width six, increasing left padding from zero to three changed request 17 from 1398 to 20110. The sweep reproduced each of the five alternative tokens for at least one shape with identical prior output IDs. These comparisons isolate shape sensitivity without assigning it to a particular GPU kernel.

**Recovery.** The [batch decoder](../fluxinfer/batched.py) flags close FP16 decisions, verifies each affected request through its last flagged output and regenerates the remaining suffix if verification fails. The [regression tests](../tests/test_queue.py) cover incorrect EOS in either direction, tied scores, caps, refills and eviction. Replay is a heuristic and can miss a shift larger than the guard margin. Keep uncached serial validation independent of the decoder.

The [first Metal run](../results/metal-parity-m3-pro.json) stopped at the first failing backend for each workload. Both differences below occurred in MLX-LM's batching paths against its own uncached serial decoder. The run stopped before testing FluxInfer continuous on either workload. Indices are zero-based.

| Shared tokens | Backend | Request | Output index | Serial token | Batched token |
| ---: | --- | ---: | ---: | --- | --- |
| 512 | MLX-LM continuous | 17 | 3 | 1398 · list | 20110 · JSON |
| 1,536 | MLX-LM fixed | 39 | 19 | 2028 · sum | 803 · add |

In a separate CPU check using the same checkpoint widened to FP32, those pairs were the two leading candidates. The score gaps were 0.00155 and 0.01388. These are consistent with rounding sensitivity. The Metal runner now captures both leading scores in an untimed replay. Check the `reproduced` flag in each diagnostic record before interpreting margins.

For future changes, repeat both 48-request queues using the [validation commands](verification.md#fp16-batch-verification). Include replay cost in queue timings. Never substitute reference tokens into a measured completion.

### 2. Measure the cost of each refill

**Replay optimization.** Three late checks accounted for 334 of 477 replayed tokens in the long continuous queue. [Layer-ordered verification](../fluxinfer/replay.py) preserves each single-token operation while reusing layer weights across up to eight candidate positions. On the [same 12 replays](../results/replay-paired-m3-pro.json), median cost fell 21.6% with identical output IDs. The [end-to-end measurements](verification.md#phase-2-results-on-m3-pro) include replay and all cache lookups.

For changes to replay, run `python -m pytest -q`, repeat the [validation commands](verification.md#fp16-batch-verification) and run the short case with `--match-order`. Check all IDs, including corrected EOS, against uncached serial generation. Use `python -m examples.bench_replay --model "$TARGET"` to compare the same flagged requests under both strategies.

Use `--profile-refills` with `--flux-only --match-order` to separate incoming prefill and merge stalls from timed throughput. The full four-mode comparison still excludes any backend that diverges from uncached serial generation.

The [long matched-order profile](../results/refill-profile-m3-pro.json) recorded 12 refills. The median stall was 77.8 ms. Across all stalls, incoming prefill took 1.195 s and merging took 0.239 s. The merges repacked 4,560 MiB of live KV data, including 2,336 MiB from survivors. The largest stall was 330 ms. Prioritize tracing prefix misses and prefill on these long stalls. Reusing survivor storage alone can only address part of the merge time.

### 3. Reuse KV buffers when requests finish

An initial [isolated benchmark](../results/merge-m3-pro.json) reserves room for the first append while packing padded histories. Run `python -m examples.bench_merge` to compare cache states and timings against MLX-LM. Across 15 alternating trials the median for packing and appending fell from 12.60 to 7.25 ms at 512 shared tokens and from 24.90 to 15.40 ms at 1,536. These synthetic results exclude model execution. The effect on queue time remains unverified.

[The decoder](../fluxinfer/batched.py) now replaces vacant rows when the new group fits the existing KV layout. A full merge handles partial refills, changes in the longest history, excessive padding and exhausted allocation capacity. Use `reuse_rows=False` as the continuous control.

The [long comparison](../results/rows-long-m3-pro.json) retained survivor rows on 10 of 12 refills. Explicit copies fell 43.0%, peak memory dropped about 23 MiB and median queue time fell 2.1%. The [matrix](../results/rows-matrix-m3-pro.json) covers batch sizes 2, 4, 6 and 8 at 512, 1,536 and 3,072 shared tokens. Keep both paths in the [benchmark](../examples/bench_rows.py) when changing scheduling policy. The tests cover immediate EOS, simultaneous completions, padding, cache growth, prefix eviction and submission order.

### 4. Choose fixed or continuous batching from workload measurements

**Implemented as an opt-in policy.** The [scheduler](../fluxinfer/scheduling.py) estimates saved decode steps against refill overhead using output caps and recent stops. [Interleaved prefill](../fluxinfer/batched.py) uses one pending request and preserves 512-token prefill boundaries. Run the [three-workload benchmark](../examples/bench_adaptive.py) and the two regression queues with the [README commands](runtime.md#adaptive-scheduling-and-interleaved-prefill).

On the [long queue](../results/adaptive-long-m3-pro.json), the policy predicted 1,024 fixed steps versus 480 continuous steps and 12 refills. The measurements confirmed those counts. On [held-out queues](../results/adaptive-queues-m3-pro.json), the policy avoided interrupting uniform-cap responses and improved the median time to first prediction for short answers versus fixed batching. It did not beat always using interleaved continuous execution in aggregate wall time. Keep the policy opt-in.

**FP16 replay forecast.** The [new policy](experiments.md#predicting-fp16-replay-cost) learns replay time per collected batch token. A schedule change requires cost observations for both strategies at the same batch width, ordered prompt lengths and caps. The [alternating trials](../results/replay-policy-queues-m3-pro.json) reduced total latency on the original short answers but increased first-prediction latency. The first forecast on new questions was unreliable. Keep the scheduler opt-in. The [uncertainty-aware policy](experiments.md#first-prediction-and-replay-uncertainty) reduced first-prediction time on short answers but did not improve held-out questions. The [prefill and p95 experiment](experiments.md#prefill-stalls-and-p95) reduced p95 first prediction by 18.4% on the long regression through delayed verification. On a synthetic private-suffix case the prefill forecast changed the order and cut p95 by 27.9%. The offline API still waits for verification. The [individual stall predictor](experiments.md#cold-scheduler-results-on-m3-pro) reduced summed median time by 2.58% against the best single static policy on six new synthetic queues. The scheduler remains opt-in. The [request-level predictor](experiments.md#replay-risk-and-early-stops-on-new-queues) now models replay exposure for long rows and early stopping on short prompts. The 128-token report saved 128 replayed tokens but raised p95 first prediction. The [long-first comparison](experiments.md#long-request-results-on-m3-pro) cut 128-token report queue p95 from 2,233 to 1,098 ms and reduced overall time by 5.80% versus chunked continuous on the same eight workloads. All 30,000 timed IDs matched. The 18 long observations make their p95 a maximum. The [compact policy](experiments.md#compact-checkpoint-results-on-m3-pro) cut peak memory by 150 MiB and private-notes replay from 71 to 12 tokens. It kept a 7.98% advantage over the strongest static policy across the eight-queue mix. Long-request p95 rose from 525 to 830 ms versus full-width adaptive.

[Priority starts and bounded KV reserves](experiments.md#m3-pro-results-with-priority-starts) brought long-request p95 to 498 ms versus 712 ms for compact in the same rerun. Peak MLX allocation fell from 1,676 to 1,656 MiB. The scheduler saved 8.23% against chunked continuous with 6,000/6,000 adaptive IDs matching serial generation. Private notes still replayed 12 tokens. The 18 long observations and a separate disrupted run limit confidence in the tail. Measure more independent long requests and monitor short-row waits. Repeat with independently designed workload shapes and a second model before making a general speed claim.

**Architecture and ablation checks completed.** The [matched experiment](benchmarks.md#m3-pro-ablation-results) compared live replay on and off with the same schedules on SmolLM2-135M, SmolLM2-360M and Qwen2.5-0.5B. The combined path saved 8.96%, 9.72% and 12.61% respectively against the fastest original static strategy. All 177,540 timed IDs matched. Long first-prediction p95 stayed below 525 ms and peak allocation stayed below compact on each model. Live replay provided most of the incremental gain over the previous adaptive scheduler on both SmolLM2 models. Keep the selector opt-in pending more independent long requests, replications across devices and comparisons with replay-enabled controls on new workloads.

**Static comparison and live KV replay.** The [opt-in selector](benchmarks.md#selector-results-on-m3-pro) saved 9.98% on 360M and 9.41% on 135M versus the fastest single static strategy on eight new queues. Long first-prediction p95 was 356 and 169 ms respectively. Both peaks stayed below compact and all 11,646 selector token IDs matched independent serial output. Predictions were correct in 14 of 16 model/queue pairs. The follow-up ablation above separates replay reuse from policy selection and adds Qwen2. Repeat on earlier holdouts and independent inputs before making a broader claim.

**Earlier cross-model validation on two SmolLM2 sizes.** The [eight-queue follow-up](experiments.md#cross-model-validation) saved 3.32% on 360M and 1.52% on 135M against their respective fastest static policies. Both stayed under 525 ms for long first predictions and below compact peak memory, with every timed ID matching serial. The earlier scheduler missed the 5–10% target on these inputs. Investigate why wide private suffixes change replay cost across seeds, compare the two policies on identical inputs, and validate on another architecture before claiming a general speed improvement.

The private-notes regression exposed a two-increment FP16 shift missed by the original guard. All batch schedules now check an absolute gap of 0.03125. Retain both benchmark seeds and independent serial verification when changing the guard.
