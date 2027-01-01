# KV reuse and FP16 verification

[FluxInfer](../README.md) · [Roadmap](../ROADMAP.md) · [Reproduction guide](benchmarks.md)

Run commands from the repository root.

### KV row reuse during continuous decoding

With `reuse_rows=True`, the decoder can replace completed rows in the existing batch. It clears stale left padding, writes the incoming histories and updates each row's position and mask. Requests keep their submission IDs even when vacancies are nonadjacent. Prefix snapshots remain private to the pool.

The fast path requires a replacement for every vacancy, an unchanged longest history and space for the next token. Padding must fit within one MLX cache growth step (256 positions on the tested version). Otherwise the scheduler repacks only live histories. Set `reuse_rows=False` to force this control path. `metrics["reused_refills"]` counts successful replacements by refill event.

Run the [paired benchmark](../examples/bench_rows.py) to compare queue time and peak MLX memory. Each method first runs one synchronized profile outside timing. Timed passes alternate order, start with fresh pools and include prefill, generation and FP16 recovery. Every output must match uncached serial MLX-LM.

```sh
python -m examples.bench_rows --model "$TARGET" --repeats 4
python -m examples.bench_rows --model "$TARGET" --long --repeats 4
```

The matrix uses 12 requests on one document with caps of 4, 8, 12 and 24. The long control uses four documents with 48 requests and caps of 16, 32, 64 and 128. `survivor_bytes` counts live history carried between batches. `repacked_bytes` counts live data explicitly written into cache rows. MLX may make internal copies, so these counters do not measure physical memory traffic.

### Milestone 3 measurements on M3 Pro

The [48-request comparison](../results/rows-long-m3-pro.json) used SmolLM2-360M FP16, six slots, a 1,536-token prefix and a 120 MiB pool. Both methods matched uncached serial generation on all 2,880 tokens in each pass. Ten of twelve refills could keep the existing rows.

| Measure | Full repack | Row reuse |
| --- | ---: | ---: |
| Median queue time, four passes | 10.545 s | 10.324 s |
| Maximum MLX memory | 1,992 MiB | 1,969 MiB |
| Live KV data repacked across refills | 4,560 MiB | 2,598 MiB |
| Total merge time, synchronized profile | 315 ms | 131 ms |

Row reuse reduced explicit KV copying by 43.0%. Median queue time fell 2.1%, with overlapping timing ranges. The last two rows come from independent profiling passes and are excluded from queue timing. Throughput also depends on prefill, replay and how often the incoming histories fit.

The [12-request matrix](../results/rows-matrix-m3-pro.json) also matched every serial ID. Each row shows four alternating trials per method. Small timing differences can be within run-to-run variation. For 3,072-token prefixes, the tokenizer warns above 2,048 tokens. The checkpoint specifies 8,192 positions and both decoders processed the full inputs.

| Shared tokens | Slots | Repack median (s) | Reuse median (s) | Repack peak (MiB) | Reuse peak (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 2 | 0.808 | 0.806 | 1,418 | 1,418 |
| 512 | 4 | 0.571 | 0.570 | 1,418 | 1,418 |
| 512 | 6 | 0.488 | 0.481 | 1,418 | 1,418 |
| 512 | 8 | 0.498 | 0.491 | 1,418 | 1,418 |
| 1,536 | 2 | 1.253 | 1.251 | 1,418 | 1,418 |
| 1,536 | 4 | 1.025 | 1.009 | 1,420 | 1,418 |
| 1,536 | 6 | 0.942 | 0.928 | 1,642 | 1,454 |
| 1,536 | 8 | 0.956 | 0.944 | 1,772 | 1,700 |
| 3,072 | 2 | 1.580 | 1.570 | 1,420 | 1,420 |
| 3,072 | 4 | 1.329 | 1.311 | 2,034 | 2,034 |
| 3,072 | 6 | 1.247 | 1.216 | 2,437 | 2,054 |
| 3,072 | 8 | 1.277 | 1.245 | 2,570 | 2,531 |

### FP16 batch verification

For FP16 logits, `decode_many` and `batch_decode` check whether two or more scores lie within 0.03125 of the maximum. This is two FP16 increments near 16. When a request finishes, FluxInfer rebuilds a private cache from its prompt and runs single-row greedy decoding through the last flagged position. If every token agrees, it keeps the remaining batch output. If any token differs, it finishes that request sequentially, honoring EOS and the original cap. Continuous mode does this before admitting more documents so the corresponding prefix is more likely to remain in the pool.

This is a heuristic. A larger score shift can escape detection, and the threshold applies only to FP16. Set `guard=False` for unverified batch experiments. The independent benchmark checks every output token against uncached serial MLX-LM. The decoder never reads those reference outputs.

Run the isolated shape experiment and both validation workloads from the repository root with the FP16 target.

```sh
python -m examples.check_fp16 --model "$TARGET"
python -m fluxinfer.queue --model "$TARGET" --flux-only --max-batch 6 --queries 12 \
  --prefix 512 --budget-mib 40 --token-pattern 4 8 12 24 --repeats 3 --inspect-scores
python -m fluxinfer.queue --model "$TARGET" --flux-only --max-batch 6 --queries 12 \
  --prefix 1536 --budget-mib 120 --token-pattern 16 32 64 128 --repeats 4 --inspect-scores
```

`--flux-only` runs both FluxInfer schedules with a fresh serial reference. The full `--continuous` comparison still reports failures from any backend. Add `--match-order` to either command to submit queries in descending cap order within each document. The report's `query_order` maps the reordered queries back to their original indices.

Queue time includes replay. `replayed_requests` counts rows checked, `corrected_requests` counts replacements, and `replayed_tokens` includes sequential continuations. `replay_seconds` includes rebuilding the cache. Pool hit and miss counts include these lookups. `batch_tokens` counts tokens collected before correction. `idle_slots` counts unused capacity across batch steps, including short groups and discarded lookahead, as `max_batch * decode_steps - batch_tokens`.

### Replay in layer order

[The verifier](../fluxinfer/replay.py) uses the already generated candidate IDs as tentative inputs. For standard full-attention MLX-LM Llama models with tied FP16 embeddings, it processes up to eight positions per layer. Each projection and attention call keeps a single-token shape. Successive calls can reuse the same layer weights. Each layer appends KV entries in token order, and the host reads the group's predicted IDs together. Short checks under four tokens and unsupported architectures use the original sequential path.

Every position through the last flagged decision is checked. When a prediction differs, later inputs in the group depend on a rejected ID. FluxInfer trims those KV entries and regenerates the suffix from the corrected token. `discarded_replay_tokens` counts these invalidated positions separately. The independent serial comparison covers every output token.

Run the paired replay measurement and a separate refill profile with the following commands.

```sh
python -m examples.bench_replay --model "$TARGET" --repeats 4
python -m fluxinfer.queue --model "$TARGET" --flux-only --match-order --profile-refills \
  --max-batch 6 --queries 12 --prefix 1536 --budget-mib 120 \
  --token-pattern 16 32 64 128 --repeats 1 --inspect-scores
```

The [paired benchmark](../examples/bench_replay.py) captures candidate outputs before correction and compares both verification strategies on the same affected requests. It warms each strategy once and alternates order. Time includes private prefill, verification and any corrected suffix with resident prefix hits. It excludes initial batch generation, snapshot construction and independent reference generation. Each complete output must match uncached serial MLX-LM.

`--profile-refills` runs one additional synchronized continuous pass and checks it separately. Each record covers admission of new rows alongside survivors, from the start of incoming prefill to materialization of the merged KV tensors. It excludes replay and survivor view construction. Byte counts exclude padding and spare capacity.

### Phase 2 results on M3 Pro

Both schedules matched uncached serial MLX-LM on **29,952 tokens across 960 request completions**. These runs used the same SmolLM2-360M FP16 checkpoint, six slots, caps and prefix budgets as Phase 1. The two short workloads ran three times each and the long workload ran four times. Times are medians and rates use tokens per queue divided by median queue time.

| Workload | Schedule | Phase 1 replay | Layer replay | Queue time | Tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| [Short](../results/layer-replay-short-m3-pro.json) | Fixed | 0.269 s | 0.233 s | 2.896 s | 198.9 |
| Short | Continuous | 0.433 s | 0.379 s | 2.313 s | 249.1 |
| [Short, matched order](../results/layer-replay-matched-m3-pro.json) | Fixed | 0.364 s | 0.304 s | 2.419 s | 238.1 |
| Short, matched order | Continuous | 0.435 s | 0.377 s | 2.305 s | 249.8 |
| [Long](../results/layer-replay-long-m3-pro.json) | Fixed | 3.570 s | 2.778 s | 16.144 s | 178.4 |
| Long | Continuous | 4.010 s | 2.900 s | 10.521 s | 273.7 |

On the long continuous workload, replay time decreased 27.7% and queue time decreased 11.6% relative to the earlier runs. Peak MLX memory remained 2,056 MiB. All 12 previously flagged requests were rechecked, including two corrections, with 477 replayed tokens per pass. These comparisons span separate benchmark sessions.

The [paired replay test](../results/replay-paired-m3-pro.json) alternated both strategies on those same 12 captured requests with resident prefixes. Median replay cost fell from 3.847 to 3.017 s, a **21.6% reduction**. All four trials favored layer order. Both strategies matched every serial completion. This test excludes the rest of the queue.

### Phase 1 baseline on M3 Pro

Both FluxInfer schedules matched uncached serial MLX-LM on every token of three short passes and four long passes, totaling 26,496 checked tokens. These SmolLM2-360M FP16 runs used six slots and four documents. Queue time and replay time are medians. Rates use output tokens divided by median queue time. Peak memory is the maximum MLX allocation across passes.

| Shared tokens | Schedule | Queue time | Tokens/s | Replay time | Checked / corrected rows per pass | Peak MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| [512](../results/verified-short-m3-pro.json) | Fixed | 2.997 s | 192.2 | 0.269 s | 6 / 0 | 1,458 |
| 512 | Continuous | 2.403 s | 239.7 | 0.433 s | 9 / 2 | 1,458 |
| [1,536](../results/verified-long-m3-pro.json) | Fixed | 17.450 s | 165.0 | 3.570 s | 13 / 1 | 1,798 |
| 1,536 | Continuous | 11.905 s | 241.9 | 4.010 s | 12 / 2 | 2,056 |

The default schedules use different admission orders. The long continuous queue filled every slot for 480 steps. Fixed batches used 1,024 steps and left 3,264 slots idle. Continuous replay consumed roughly a third of total time.

With [matched ordering](../results/matched-short-m3-pro.json) on the short queue, fixed batching dropped from 192 to 128 steps. Across three additional passes both modes matched all IDs. Continuous batching took 2.439 s versus 2.641 s for fixed batching, a 7.6% reduction with the same admission order.

An earlier version deferred continuous replay to the end of the queue. On the [short](../results/deferred-replay-short-m3-pro.json) and [long](../results/deferred-replay-long-m3-pro.json) workloads it incurred eight prefix misses per pass. Checking completed rows before refilling reduced that to four. Long median replay time fell from 4.825 to 4.010 s across separate runs. Fixed timings also varied, so the total timing difference cannot be attributed solely to cache reuse. Native MLX-LM batching still diverged from its serial reference in the comparison runs. Failed timings are excluded.

### Earlier 48-request Metal checks on M3 Pro

Each cell counts requests whose entire output matched uncached serial MLX-LM. These FP16 runs used SmolLM2-360M-Instruct with six slots, before the change to reserve space for the first KV append.

| Backend | [512 shared tokens](../results/parity-short-m3-pro.json) | [1,536 shared tokens](../results/parity-long-m3-pro.json) |
| --- | ---: | ---: |
| FluxInfer fixed | 48/48 | 47/48 |
| MLX-LM fixed | 48/48 | 46/48 |
| FluxInfer continuous | 46/48 | 46/48 |
| MLX-LM continuous | 47/48 | 47/48 |

In one short pass both fixed modes matched all 576 output tokens. FluxInfer took 2.652 s (217.2 tokens/s) and MLX-LM took 3.025 s (190.4 tokens/s). Repeat this comparison with rotating order before drawing a throughput conclusion. Both continuous modes failed on the short queue and all four modes failed on the first long pass, so their timings are excluded.

Untimed replay reproduced all nine first differences across five distinct request positions. Both predictions had the same two leading tokens. One path tied and the other had a gap of 0.015625. The [shape experiment](../examples/check_fp16.py) checks prefix state and varies batch width and padding independently of replay.

### CPU batch planning

The planner now groups each prompt by prefix once and reuses those groups for length bucketing. Run `python -m examples.bench_schedule` from the repository root to compare against the two-pass algorithm from `eafcaad`. This benchmark needs only Python and excludes KV construction, prefill and generation.

On the M3 Pro, [15 alternating trials](../results/schedule-m3-pro.json) scheduled 1,024 requests across 64 documents with 1,536-token prefixes and a six-request cap. Median planning time fell from 16.11 to 8.16 ms for equal lengths and from 16.21 to 8.13 ms for padded batches. All groups and their order matched the prior planner.

### Queue measurements on M3 Pro

```sh
python -m fluxinfer.queue --model "$TARGET"
python -m fluxinfer.queue --model "$TARGET" --max-batch 4
python -m fluxinfer.queue --model "$TARGET" --max-batch 6 --pad
```

The workload interleaves six questions for each of four synthetic rail logs. SmolLM2-360M-Instruct runs in FP16. Prompts contain 1,580–1,586 tokens, including a 1,536-token shared document prefix. A 120 MiB pool fits two 60 MiB snapshots. Each timed queue starts empty and includes scheduling, prefill, cache misses, generation and synchronization. Loading and tokenization are excluded. Each mode warms up on one short completion, then runs three times in rotating order. Each measured queue emitted 2,968 tokens with a limit of 128 per request.

[Serial measurements](../results/queue-m3-pro.json) show the scheduling effect. Native MLX-LM `generate_step` took a median 30.30 s in arrival order (24 misses) and 24.67 s grouped by document (4 misses). The grouped FluxInfer pipeline took 24.85 s. Scheduling drove the improvement in this comparison.

[Equal-length microbatches](../results/batched-m3-pro.json) compare FluxInfer with MLX-LM's `BatchGenerator` on identical groups, including the same per-request prefill. Every document produces groups of one, two and three questions under the four-request cap. All runs matched serial greedy IDs.

| Backend | Median queue time | Output tokens/s |
| --- | ---: | ---: |
| Grouped MLX-LM serial | 24.610 s | 120.6 |
| Grouped MLX-LM BatchGenerator | 13.927 s | 213.1 |
| FluxInfer equal-length batches | 13.600 s | 218.2 |

FluxInfer used 2.35% less time than the matched batch control. It uses a single cache offset for equal-length rows and extracts only greedy IDs. Native MLX-LM supports more features including per-token log probabilities and dynamic batch membership. This comparison holds schedule and batch membership fixed. A server that can freely mix requests may behave differently.

[Mixed lengths, six requests per document](../results/padded-m3-pro.json) allow all questions on a log to decode together. Each backend uses the same inputs, document order, cache size and per-request prefill. Both batched implementations use the same four groups of six. FluxInfer performs greedy lookahead and stops collecting each row at EOS. MLX-LM manages the active sequences through its general-purpose generator.

| Backend | Median queue time | Output tokens/s |
| --- | ---: | ---: |
| Grouped MLX-LM serial | 24.784 s | 119.8 |
| Grouped MLX-LM BatchGenerator | 9.273 s | 320.1 |
| FluxInfer mixed lengths | 8.156 s | 363.9 |

This reduced median time by **12.0%** versus the matched batch generator. The larger change from the four-request experiment combines a higher cap with mixed lengths. The small number of runs and repeated synthetic workload limit generalization.

FP16 greedy parity is workload-dependent. An experimental version that batched prefill changed a token, so this implementation preserves per-request prefill shapes. The benchmark rejects any token mismatch against serial MLX-LM. It measures token agreement and runtime, without evaluating answer quality.
