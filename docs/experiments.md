# Scheduler experiments before the freeze

[FluxInfer](../README.md) · [Roadmap](../ROADMAP.md) · [Reproduction guide](benchmarks.md)

Run commands from the repository root.

These are historical measurements. For the frozen comparison, see [Milestone 4](benchmarks.md).

### Cross-model validation

[bench_holdout.py](../examples/bench_holdout.py) separates pilot queues from validation. The [360M pilot](../results/holdout-360m-pilot.json) was a single timed round during concurrent GPU work. It exposed delayed long rows and unnecessary replay. Its timings are unsuitable for speed claims.

The updated opt-in policy can move long requests across document boundaries when they fit in the first batch, preserve resident priority, span less than one block of prompt-length variation in that batch and do not increase simulated decode steps in any scenario. Splitting groups can cause extra cache misses. Before a cold first-wave admission evicts the oldest prefix, the scheduler now starts pending first-wave users of that prefix. The order of the physical merge is unchanged. When a planned handoff reaches a single survivor with no close decisions, it keeps decoding with the guard enabled. A later flag still triggers verification using the retained private checkpoint. The earlier policy (`--before-cache`) skipped clean handoffs only when shared steps outnumbered the remaining tokens and did not check imminent evictions.

Use unquantized checkpoints and the same device for all comparisons. The second checkpoint is HuggingFaceTB/SmolLM2-135M-Instruct at revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`.

```sh
python -m examples.bench_holdout --validation --before-cache --seed 96221 --model "$TARGET" --output validation-360m.json
python -m examples.bench_holdout --validation --before-cache --seed 96221 --model "$SECOND" --output validation-135m.json
python -m examples.bench_holdout --validation --seed 194021 --model "$TARGET" --output cache-360m.json
python -m examples.bench_holdout --validation --seed 194021 --model "$SECOND" --output cache-135m.json
python -m examples.report_long_first cache-360m.json
python -m examples.report_long_first cache-135m.json
```

Each model gets the same eight new synthetic queues and one warm-up followed by three timed rounds with rotated policy order. Every output is compared to uncached greedy generation from that model. The long-request statistic pools 30 first predictions (ten distinct requests with caps of at least 64, each repeated three times). Nearest-rank p95 is the second slowest prediction, before correction. The speed target compares sums of queue medians with the fastest single static strategy for each model. Peak memory is the largest timed MLX allocation, compared both to compact on the same inputs and to the original 1,676.13 MiB ceiling. The smaller model shares the same architecture family. These synthetic inputs do not establish performance for other architectures or live arrivals.

The first cross-model run (96221) used previously untested queue shapes. It led to the cache changes above. The follow-up (194021) uses the same shapes, caps and question templates with new document data and a new order for the same chat questions. It tests sensitivity to input data. Differences between the two seeds cannot isolate the effect of a code change. Each run compares against compact and all three static strategies on the same inputs. The optional process gate waited for competing jobs outside timers. Initial 360M trials had interruptions and seven timed retries across the controls.

| Model and seed | Adaptive | Best static | Time saved | Long p95 | Peak vs compact (MiB) | Adaptive IDs matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [360M, 96221](../results/holdout-360m-validation.json) | 14.118 s | 14.467 s continuous | 2.41% | 365 ms | 1,638 vs 1,659 | 5,202/5,202 |
| [135M, 96221](../results/holdout-135m-validation.json) | 8.013 s | 7.861 s chunked | −1.93% | 167 ms | 817 vs 844 | 5,484/5,484 |
| [360M, 194021](../results/holdout-360m-cache.json) | 13.945 s | 14.424 s chunked | 3.32% | 392 ms | 1,638 vs 1,659 | 5,205/5,205 |
| [135M, 194021](../results/holdout-135m-cache.json) | 8.162 s | 8.288 s continuous | 1.52% | 166 ms | 831 vs 847 | 5,484/5,484 |

**The 5% speed goal remains open.** All four runs stayed below 525 ms for long first predictions and below compact peak allocation. The follow-up on 360M saved 0.23% over compact and 135M saved 0.56%. On 360M repairs, both policies recorded seven prefix misses. On amendments, adaptive replayed 68 tokens versus 14 for chunked and took 2.13 s versus 1.77 s. On 135M, continuous was already competitive on most queues. Keep the scheduler opt-in. The earlier 8.23% saving below applies to the original tuning suite and scheduler version.

### Earlier first predictions with compact checkpoints

The original priority policy can give the first batch's long requests a head start without changing the positions at which the rows join. This applies to an initial batch with at least two long requests, at least one shorter request, and a prompt length spread below one 512-token block. A planned serial handoff still uses the single-lead path. A long request has an output cap of at least 64 tokens.

After selecting the batch, the scheduler prioritizes resident prefixes, and starts long rows before short rows within each residency class. It charges the extra launches when choosing between fixed and continuous execution. Each row gets one greedy token from its private prefill cache. Rows that stop immediately leave the queue. The decoder merges all survivors in the original batch order after each has advanced once. These temporary prefill caches are released after the merge. This path adds no replay checkpoints. It can make some short rows wait longer, and serial starts cost more decode launches.

During continuous execution the new policy also bounds extra space for appending to padded KV buffers. A fresh merge reserves the smaller of one cache allocation step and the largest output cap in the queue. If a later refill needs more room, normal cache growth still applies. The bound covers additional slots, not live history or a hard byte budget.

Inspect `decision.first_wave` for the initial prediction order and `decision.kv_reserve` for the cap on extra positions, or use `AdaptiveScheduler(early_wave=False)` to select the prior compact scheduler. Compare all policies and calculate long-request p95 with the same workload and seed.

```sh
python -m examples.bench_request_risk --model "$TARGET" --extended --seed 62357 --repeats 3 --early-wave > early-wave.json
python -m examples.report_long_first early-wave.json
```

The first-token timer measures the host's first prediction from submission, before any later correction. The offline API returns completed outputs. The long-request p95 is the nearest-rank percentile across all timed requests with caps of at least 64. For this mix of six such rows repeated three times, p95 is the maximum of 18 samples.

#### M3 Pro results with priority starts

The [full rerun](../results/early-wave-m3-pro.json) used FP16 SmolLM2-360M-Instruct on eight synthetic queues with seed 62357. Each policy ran one warm-up and three timed trials per queue with fresh pools and schedulers. The optional process check retried two fixed trials for overlap and no adaptive trials. All 30,000 timed token IDs across five policies matched uncached serial greedy decoding, including 6,000 from the new scheduler.

| Policy | Sum of queue medians | Long first prediction p95 | Peak MLX allocation |
| --- | ---: | ---: | ---: |
| Fixed | 17.514 s | 3,332 ms | 1,458 MiB |
| Continuous | 15.860 s | 2,266 ms | 1,729 MiB |
| Chunked continuous | 15.314 s | 1,865 ms | 1,727 MiB |
| Previous compact | 14.141 s | 712 ms | 1,676 MiB |
| Compact with priority starts | 14.053 s | 498 ms | 1,656 MiB |

The new scheduler took 8.23% less time than chunked continuous, the fastest single static strategy across the mix. It took 0.62% less time than the compact control. On the uneven queue the second long request's median first prediction fell from 554 to 270 ms. The slowest long prediction was on private notes, where all three adaptive trials replayed 12 tokens and corrected one request each. Queue-wide private-notes p95 increased slightly from 2,105 to 2,114 ms (median across trials). These queues informed tuning, and peak allocation varies between runs. The 525 ms goal was met in this comparison only.

An [initial trial](../results/early-wave-wide-trial-m3-pro.json) also started wide batches this way. It reached 265 ms long-request p95 but increased private-notes replay from 12 to 72 tokens, leaving only a 4.20% advantage over the best static strategy. The current policy keeps the compact start in those batches. The [next trial](../results/early-wave-reserve-trial-m3-pro.json) restored 12 replayed tokens and achieved 473 ms p95, but one private-notes run reached 1,728 MiB. This prompted the bounded KV reserve.

The [first run with bounded reserves](../results/early-wave-slowdown-m3-pro.json) experienced a large slowdown during private notes. All five strategies took 20–26 s in the last round of that queue, up from roughly 2–3 s in the first. Adaptive long-request p95 reached 5,537 ms and peak allocation was 1,698 MiB. The slowdown affected different numbers of timed rounds per strategy, so the aggregate comparison was unreliable. All IDs still matched. The entire benchmark was repeated from scratch.

### Limiting private KV checkpoints

The opt-in scheduler defaults to `AdaptiveScheduler(compact=True)`. It retains one private checkpoint for a planned serial handoff and none otherwise. Other flagged rows rebuild their private KV state through the usual prefix pool. This saves memory at the cost of occasional extra prefill. The bound applies to replay checkpoints only. Active decode caches, a staged prompt, temporary merges and resident prefix snapshots still require their own memory.

When the first admission spans at least one 512-token block in prompt lengths and no handoff is planned, the scheduler preserves the document order and starts all rows in the batch together. This avoids shifting a single row by an extra position in a heavily padded batch. Changing the layout can affect FP16 margins. The guard still checks the original threshold of 0.03125 and verifies every flagged request.

The decision trace exposes `checkpoint_limit` and `wide_start`. The run records `peak_checkpoints` and `checkpoint_hits`. Use `AdaptiveScheduler(compact=False)` to restore the full-width checkpoint policy. Run the comparison and report with the same model as above.

```sh
python -m examples.bench_request_risk --model "$TARGET" --extended --seed 62357 --repeats 3 --compact > compact.json
python -m examples.report_long_first compact.json
```

#### Compact checkpoint results on M3 Pro

The [compact comparison](../results/compact-m3-pro.json) used FP16 SmolLM2-360M-Instruct, the same eight queues, a fresh prefix pool and a fresh scheduler for every trial. Three timed rounds followed one warm-up for each strategy. The run used the same optional contention check as the long-first comparison below. Seven timed samples were retried when other benchmark processes were detected. There was still timing variation. All 30,000 timed output IDs combined across the five strategies matched uncached serial generation, including EOS.

| Strategy | Sum of median queue times | Peak MLX memory | Long-request p95 |
| --- | ---: | ---: | ---: |
| Fixed | 17.262 s | 1,458 MiB | 3,253 ms |
| Continuous | 16.256 s | 1,729 MiB | 1,619 ms |
| Chunked continuous | 15.470 s | 1,727 MiB | 1,642 ms |
| Full-width adaptive | 14.599 s | 1,826 MiB | 525 ms |
| Compact adaptive | 14.235 s | 1,676 MiB | 830 ms |

Compact adaptive took 7.98% less time than the best single static strategy and 2.49% less than the full-width policy. Peak allocation fell by 150 MiB (8.2%). On private notes, replay fell from 71 tokens to 12 and median time fell from 2.794 to 2.447 s. Chunked continuous still finished this queue in 2.423 s. Rebuilding private state also cost time on the late report (1.752 to 1.805 s).

Long-request p95 worsened versus full-width adaptive. With 18 observations per strategy this statistic is the maximum. Both maxima occurred on the uneven queue. The compact policy also made the long private-notes row wait for the rest of its first batch, increasing its median time to first prediction from 126 to 462 ms. Queue-wide private-notes p95 stayed close (1,936 to 1,927 ms). These are internal prediction timings before verification. The results describe this workload and device only.

### Starting long requests early

The adaptive policy considers the wait for long rows when comparing document orders. A cap of at least 64 tokens qualifies. When at most one batch of rows qualifies, the planner rewards an earlier last long admission only if the alternate order does not increase modeled decode and refill time. Resident documents retain priority.

In continuous mode, if the first row qualifies, it gets one private greedy step before other rows join. This first token is part of the returned sequence. The decoder keeps its private KV state and uses separate merged storage for batch steps. The full-width control may also reuse private prompt caches for verification of other rows, retaining up to the active width. The compact policy retains only the planned handoff checkpoint. These private KV buffers count toward observed peak memory and are outside the resident prefix budget.

For a long row expected to outlast its peers, the scheduler compares the estimated cost of checking the shared portion against replaying later. When a handoff is selected and no other work remains, the decoder verifies all batched IDs after the first token through the first mismatch or the end of that prefix. It uses the verified cache to continue serial greedy generation, stopping at EOS or the original cap. This can check extra positions on a request that would have had no close decisions. The existing guard stays active on batched tokens. Inspect `decision.lead_request`, `decision.handoff_steps`, `handoff_verified` and `checkpoint_hits` in the trace. Set `AdaptiveScheduler(long_first=False)` for the earlier request-aware scheduler.

```sh
python -m examples.bench_request_risk --model "$TARGET" --extended --seed 62357 --repeats 3 --long-first > long-first.json
python -m examples.report_long_first long-first.json
```

The [report](../examples/report_long_first.py) calculates nearest-rank p95 across long requests from all timed passes. In this mix there are six qualifying requests per pass. With three passes p95 is the maximum of 18 observations. Queue p95 includes every row in the named workload and is summarized by its median across passes. Both measure offline host observation of first predictions before any subsequent correction. The timer for total completion includes verification. The time comparison sums per-queue medians for the same FP16 model, inputs, prefix budget and active width. Every timed and warm-up output must match independent serial MLX-LM.

#### Long-request results on M3 Pro

The [eight-queue comparison](../results/long-first-m3-pro.json) used the existing seed 62357 regression mix with SmolLM2-360M-Instruct FP16. Three timed trials followed one warm-up per strategy, with fresh scheduler history and rotating method order. A competing benchmark disrupted the initial attempt. The reported run used `--wait-for '[P]ython (-B )?-m (quantforge[.]|benchmarks[.])'` to wait outside timers for those jobs. One previous-policy trial was retried after detecting overlap at completion. This check cannot detect every source of contention.

| Strategy | Sum of median times | Long-request p95 first prediction | Peak MLX memory |
| --- | ---: | ---: | ---: |
| Fixed | 17.050 s | 2,664 ms | 1,458 MiB |
| Continuous | 15.866 s | 1,751 ms | 1,729 MiB |
| Chunked continuous | 15.847 s | 1,683 ms | 1,727 MiB |
| Previous adaptive | 15.137 s | 1,484 ms | 1,725 MiB |
| Long-first adaptive | 14.927 s | 527 ms | 1,826 MiB |

Total time fell 5.80% versus the fastest single static strategy and 1.38% versus the previous scheduler. Adaptive finished the mix fastest in each round. All 30,000 timed token IDs across the five strategies matched uncached serial generation. The guard remains heuristic. These results cover a known synthetic mix on one model and device.

For the 128-token report queue, p95 across all requests fell from 2,233 to 1,098 ms. The new policy took 128 instead of 184 decode steps and verified 40 shared steps before switching to serial execution. Replay rose from 23 to 63 tokens. On the uneven queue, prioritizing the second large request reduced decode steps from 88 to 80. The private-notes workload regressed from 2.748 to 2.863 s with 71 replayed tokens instead of 12. Late-report queue p95 also rose from 1,043 to 1,082 ms. Peak memory increased by 101 MiB versus the previous scheduler.

### Replay risk and early stops on new queues

Use `AdaptiveScheduler(long_first=False)` for the request-aware control or `AdaptiveScheduler(request_aware=False)` to reproduce the previous individual-stall policy. Both use identical FP16 verification. Inspect `metrics["decision"]` for the following estimates.

* **Long requests.** For caps of 64 or more, `long_replay` estimates each row's probability of at least one near tie and expected verification length if batched. The scheduler simulates whether the row starts with a peer. A lone survivor retains batched history and remains subject to checks. A row decoded alone from the start has no batching-induced replay cost. The predictor assumes guarded FP16 when scheduling, and only trains from actual checked FP16 positions. Set `replay_aware=False` to disable replay prediction while retaining the guard.
* **Learning.** `metrics["fp16_checks"]` records [checked positions, flagged positions] per submitted row before any correction. The prior is four near ties per 128 tokens, updated from the last 128 checked long rows. With independent per-token flag probability p and n generated tokens, the chance of replay is 1 − (1 − p)ⁿ. Expected verification length is n minus the expected trailing run of unflagged tokens. The cost estimate allows 75% of a batch step per verified token plus private prefill when flagged. These heuristic constants can misprice correlated ties, prefix eviction and regenerated suffixes.
* **Schedule selection.** With fewer than two matching replay sources, the decision score subtracts `extra_replay_ms`, the estimated continuous cost minus fixed cost for long rows. To avoid changing schedules on weak evidence, it uses the mean per-token flag rate minus one posterior standard deviation under a Beta(4, 124) prior. The trace shows the mean-rate forecast and the discounted `priced_rate` and `priced_delta_ms`. Use `risk_margin=0` to remove the uncertainty discount. Paired measurements supersede that adjustment. The existing `predicted_savings_ms` remains the raw queue forecast before risk and latency adjustments.
* **Chat.** When EOS stopping is enabled, queues with all input lengths between 8 and 128 and caps of at least 16 use a short-prompt prior. It mixes answers of 8, 10, 12, 16 and 20 tokens with three capped answers across eight rotated scenarios. Actual completion lengths replace this prior after the first such queue. Capped responses count as censored. The scheduler keeps up to 128 observations separately from document queues. Check `chat_stop_source`, `expected_early_stops` and `expected_tokens`. This is a shape heuristic, so short code or prose can be misclassified. It never reduces a requested output limit.

Run the five-way comparison with fresh policy state and a fresh prefix pool per trial.

```sh
python -m examples.bench_request_risk --model "$TARGET" --seed 71923 --repeats 3 --risk-margin 0
python -m examples.bench_request_risk --model "$TARGET" --seed 62357 --repeats 3 --extended
```

The [first comparison](../results/request-risk-raw-m3-pro.json) used the mean risk without a discount. Both 96-token reports had zero flagged positions on the earlier continuous policy, so selecting fixed cost time. Overall the unadjusted policy lost 1.69% to the previous scheduler on that seed. The two chat queues finished in 1.113 and 2.651 s versus 1.336 and 2.898 s previously. The model forecast 7.5 and 10 early stops against 8 and 10 observed. Predicted total output counts were 243 and 420 against 211 and 533 observed. The raw run motivated the uncertainty discount.

The [extended comparison](../results/request-risk-m3-pro.json) used a new seed, a different 16-question chat and a second pass over the early report with its longest cap raised from 96 to 128. Across eight queues on M3 Pro, summed median times were 17.194 s adaptive, 17.801 s previous, 17.988 s chunked continuous, 18.627 s continuous and 24.222 s fixed. This is a 3.41% reduction against the previous scheduler and 4.41% against the best single static policy in this run. Timing varied substantially even with identical schedules. The late report took 1.85–4.05 s on adaptive despite unchanged steps and replay counts. Treat these percentages as preliminary. The two seeds use different workloads and do not isolate the impact of the uncertainty discount.

| Queue | Previous → adaptive decode steps | Replayed tokens | p95 first prediction | Median completion |
| --- | ---: | ---: | ---: | ---: |
| Extended report | 128 → 184 | 151 → 23 | 1,808 → 3,040 ms | 4.511 → 3.301 s |
| Chat | 78 → 61 | 64 → 81 | 880 → 475 ms | 1.339 → 1.348 s |
| New chat | 170 → 115 | 55 → 70 | 1,698 → 997 ms | 2.082 → 1.765 s |

The revised policy kept both 96-token reports continuous and used fixed batching for the 128-token report. The 12- and 16-question queues had 8 and 11 early stops against predictions of 7.5 and 10. First predictions precede verification. All 30,000 timed IDs in the extended comparison and 28,200 in the initial experiment matched independent serial greedy MLX-LM across all five strategies. This is measured agreement on these workloads only.

### Predicting individual prefill stalls

The default opt-in scheduler forecasts blocking prompt preparation immediately before each admission. Inspect `metrics["prefill_stalls"]` for request indices, staged tokens, predicted milliseconds and actual host milliseconds. Each observation covers all rows admitted together, including the initial batch. It excludes work already staged between steps, merging, decoding and FP16 recovery. A fully staged row may still have a small amount of Python and cache setup work left. To compare with aggregate prefill, add `staged_ms` to the sum of `actual_ms`.

The model counts unprepared prefix chunks once per document in the admission and private chunks once per row. It estimates separate milliseconds per unit for waves with and without cold prefix work. A new observation contributes 25% of the updated rate, clipped to half to twice the previous rate. This updates subsequent forecasts within the queue. Estimates assume a shared snapshot fits in the pool. The queue plan stays fixed until the next submission.

Before execution the scheduler tries placing high-cap documents earlier, leaving resident documents first and keeping each prefix together. It estimates the largest blocking wave, crediting the first staged row when its chunks fit between admissions. It discounts predicted decode and merge savings for higher peak prefill, later p95, increased median wait and variability across early-stop scenarios. A change must save more than one modeled step after these penalties. The decision trace includes `continuous_peak_prefill_ms` and `document_order`, the latter a list of original request indices when the alternative wins. Use `AdaptiveScheduler(individual_stalls=False)` to keep the previous policy.

Run the cold-start comparison with the same FP16 target as above.

```sh
python -m examples.bench_unseen --model "$TARGET" --seed 49361 --repeats 1
python -m examples.bench_unseen --model "$TARGET" --seed 86713 --repeats 4
```

The first seed is a correctness regression. The original 0.015625 guard missed a difference in `private_notes` at zero-based request 8, output 39. Serial MLX-LM tied IDs 198 and 11131 at log probability −1.046875 and chose 198. In diagnostic runs, fixed, continuous and adaptive chose 11131 at logit 17.625 over 198 at 17.59375. The wider guard now includes that gap across all policies. Earlier results elsewhere in this document used the original margin and have different replay costs. The second seed changes log values, question assignments and chat order while retaining the same workload shapes and caps.

The [benchmark](../examples/bench_unseen.py) compares padded fixed, continuous, chunked continuous and adaptive on synthetic sensor logs and unrelated chat prompts. Each timed trial starts with a fresh prefix pool and no scheduler history. One warm-up per strategy is excluded. Four timed trials rotate execution order. Every output including EOS must match uncached serial MLX-LM before reporting timings. The aggregate score sums per-workload median elapsed seconds, including all verification and scheduling. The best static control is one strategy used across the entire mix.

#### Cold scheduler results on M3 Pro

The [held-out run](../results/unseen-m3-pro.json) used FP16 SmolLM2-360M-Instruct. The decoder and scheduler source digest matches the [single-pass regression](../results/unseen-regression-m3-pro.json). These are new synthetic inputs from the same workload families. Each cell is the median queue time in seconds over four trials. The final row sums unrounded medians.

| Queue | Fixed | Continuous | Chunked continuous | Adaptive |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 1.008 | 1.005 | 1.012 | 1.009 |
| Late report | 1.969 | 2.174 | 2.220 | 2.139 |
| Early report | 1.835 | 2.157 | 2.140 | 2.134 |
| Uneven | 3.378 | 2.495 | 2.552 | 2.273 |
| Private notes | 3.154 | 2.533 | 2.514 | 2.407 |
| Chat | 1.240 | 1.112 | 1.116 | 1.216 |
| Total | 12.585 | 11.475 | 11.553 | 11.178 |

Adaptive saved 2.58% versus always using continuous batching and had the lowest summed time in each round. It beat every static control on two of six individual workloads. Uneven demand fell from 100 continuous steps to 88. On the early report, adaptive spent 680 ms replaying 88 tokens while fixed needed no replay. Chat chose fixed from equal caps and missed early stops. The single-pass regression seed was 0.23% slower than chunked continuous. These results do not establish a general speed advantage.

All 21,552 timed output IDs across the four strategies on the held-out mix and 5,388 on the regression seed matched serial greedy MLX-LM. Median absolute forecast error was 4.06 ms across 124 adaptive admissions, including 52 with no modeled work remaining after staging. For the 72 with remaining work it was 12.40 ms, and for the 36 cold admissions it was 37.49 ms. Total absolute error divided by total observed blocking prefill time was 12.37%. These errors concern individual admissions, unlike the historical aggregate prefill measurements below.

### Prefill stalls and p95

The scheduler estimates one cold prefix build per nonresident document plus each request's private prefill. Each chunk costs one launch unit plus one unit per 64 tokens. The initial unit is 10 ms. After each queue the scheduler moves halfway toward the measured cost per unit, clipping the measured-to-predicted ratio to 0.25–4. Compare `metrics["decision"]["predicted_prefill_ms"]` with `metrics["prefill_ms"]`. Measured host time includes staged work and ordinary prompt preparation. Replay prefill is counted separately in replay time. Oversized snapshots and evictions can cause extra builds.

For each candidate order, `continuous_p95_admission_ms` estimates elapsed decode, refill and prefill time through the first prediction of the nearest-rank p95 request, including all simultaneous admissions. It excludes replay and assumes no overlap. The scheduler discounts the absolute p95 difference by 5% of estimated total prefill to limit sensitivity to noise, then weights the remaining signed saving twice as heavily as the average of mean and median wait savings. The queue-wide prefill total is common to both schedules, so it cancels out of the fixed versus continuous score.

During continuous execution, completed rows can wait for FP16 verification while another row gets its first prediction. Only row indices and check lengths are queued. A cached check updates LRU recency at completion and skips the second refresh during replay. The decoder drains checks before admitting or staging a cold document, before replaying a missing prefix and at queue completion. All policies use the same guard and verification algorithm. Use `AdaptiveScheduler(stall_aware=False)` to restore the earlier latency policy and immediate checks.

```sh
python -m examples.bench_replay_policy --model "$TARGET" --stalls
python -m examples.bench_replay_policy --model "$TARGET" --stalls --short --repeats 2
python -m examples.bench_replay_policy --model "$TARGET" --stalls --long --repeats 2
python -m examples.bench_replay_policy --model "$TARGET" --stalls --tail
```

An [initial long trial](../results/stalls-long-m3-pro.json) refreshed cache entries during delayed verification and raised prefix misses from four to six. The revised policy preserved all four misses and the same 516 replayed tokens as the control in both timed long runs. In the final alternating comparisons on M3 Pro, the [48-request long queue](../results/prefill-long-m3-pro.json) improved from 10.36 to 8.45 s p95 and the [short queue](../results/prefill-short-m3-pro.json) from 2.17 to 2.07 s. Total queue time changed by less than 0.4% on each. These are medians of two timed runs per policy after one warm-up. Both policies picked the same admission orders here. Delaying verification reduced the wait for an internal prediction, with no demonstrated speedup for returning verified results.

Across the [five smaller queues](../results/prefill-queues-m3-pro.json), p95 changed by less than 0.6% in either direction. Across all seven standard queues, median absolute percentage error for total prefill was 0.88% over 24 timed stall-aware runs after warm-up. This measures aggregate prefill, not individual stalls or full first-token latency.

In the [synthetic 20-request stress test](../results/prefill-tail-m3-pro.json), both policies chose short jobs first in the first document when the two documents were equally sized. Extending the last request's document from 512 to 1,536 target tokens while keeping its cached prefix at 512 changed the new policy to longest-first. Median p95 fell from 1,100 to 793 ms and the slowest first prediction fell from 1,100 to 1,004 ms over four timed trials per policy. Replay work also fell from 12 to 8 tokens. This case was designed to exercise the decision. Across all nine cases the two policies matched all 24,912 timed token IDs combined against uncached serial generation.

### First prediction and replay uncertainty

Within the opt-in scheduler, the default policy tries shorter caps first in the first half of prefix groups or in all groups except the last. It retains longest-first order in the last group. It rejects changes that delay the last modeled admission or add more than 5% of baseline decode time in any simulated stop scenario. The remaining orders compete on median and mean admission wait saved, less extra cost and one standard deviation of the gain. Real prefill and replay can still delay the tail.

With first-prediction measurements for both schedules on the same layout, the scheduler weights the replay difference by `n/(n+1)` times the absolute difference divided by the sum of that difference and the two replay standard deviations. Here `n` is the smaller sample count. It also compares the median across runs of the average of median and p95 first-prediction times. It discounts this advantage by the sum of their standard deviations and caps it at 5% of fixed decode time in either direction. These are heuristics. A positive `decision_score_ms` selects continuous admission. The trace retains the unadjusted `predicted_savings_ms`. Use `AdaptiveScheduler(latency_aware=False)` for the replay-only control.

Run the alternating comparison with a fresh pool per trial.

```sh
python -m examples.bench_replay_policy --model "$TARGET" --latency
python -m examples.bench_replay_policy --model "$TARGET" --latency --short --repeats 2
python -m examples.bench_replay_policy --model "$TARGET" --latency --long --repeats 2
```

On [M3 Pro](../results/latency-queues-m3-pro.json), the median of four run medians for short answers fell from 314 to 187 ms, while total queue time rose from 902 to 919 ms. Mixed caps improved from 842 to 795 ms but p95 rose from 1,568 to 1,601 ms. Held-out questions showed no improvement (186 to 188 ms). The [48-request short queue](../results/latency-short-m3-pro.json) improved from 1,172 to 1,014 ms over two trials per policy. On the [48-request long queue](../results/latency-long-m3-pro.json), median first prediction fell from 5.45 to 4.70 s, but p95 rose from 10.02 to 11.55 s and total time rose from 10.93 to 11.93 s over two trials per policy. Both policies matched all 22,160 timed token IDs combined across the seven workloads against uncached serial MLX-LM. These timings measure the first prediction before verification. The API returns completed outputs.

### Predicting FP16 replay cost

The opt-in scheduler learns from the last 64 guarded FP16 queues. It divides total replay milliseconds by the number of batch tokens collected before correction, including queues with zero replay. Multiplying that rate by the predicted output length gives a queue cost that includes private prefill, verification and any regenerated suffix. The predictor retains sizes, a layout hash and timing aggregates. It never stores prompt or output IDs.

The replay-only control selects continuous batching when this raw estimate is positive.

```text
predicted_savings_ms = (fixed_steps - continuous_steps) * step_ms
                     - expected_refills * refill_ms
                     + fixed_replay_ms - continuous_replay_ms
```

Compare `metrics["decision"]["fixed_replay_ms"]` and `continuous_replay_ms` with `1000 * metrics["replay_seconds"]` for the selected schedule. The decision's `replay_sources` counts schedules observed at the same width and ordered prompt lengths and caps. With one source, both forecasts use that rate. With none, the scheduler pools observations at the same width with similar average lengths and caps, grouped by powers of two. With no data the estimate starts at zero. Only two matching sources can change the schedule through this empirical term. The request-level risk model can separately affect a cold decision. Different prompt contents can still have different costs at the same lengths.

Reuse the same scheduler across related submissions. To seed a missing schedule from an independently validated control, call `scheduler.record_replay(inputs, limits, width, metrics)` with its per-request cap list and the metrics from an explicit padded fixed or continuous run. Adaptive runs already record their own costs. `AdaptiveScheduler(replay_aware=False, latency_aware=False)` restores the previous scheduling formula while retaining FP16 verification and correction.

```sh
python -m examples.bench_replay_policy --model "$TARGET"
python -m examples.bench_replay_policy --model "$TARGET" --short --repeats 2
python -m examples.bench_replay_policy --model "$TARGET" --long --repeats 2
```

#### Replay forecast results on M3 Pro

The [policy comparison](../results/replay-policy-queues-m3-pro.json) alternated the old and new formulas with separate scheduler history, one warm-up and four timed trials per workload. The three question sets shared policy history in sequence. The [short](../results/replay-policy-short-m3-pro.json) and [long](../results/replay-policy-long-m3-pro.json) regression queues used two timed trials each. All 22,160 timed tokens across both policies matched uncached serial MLX-LM, including EOS. This is measured agreement on these inputs. FP16 verification remains heuristic.

On the original short answers, the third timed decision predicted 20.5 ms of fixed replay and 155.6 ms of continuous replay. The scheduler chose fixed and spent 20.7 ms replaying. Across the four passes, it used continuous twice and fixed twice. Median queue time fell from 858 to 834 ms, while median first-prediction latency rose from 174 to 232 ms. The policy optimizes total time.

On the two new question sets the policies both chose continuous. First-use forecasts were inaccurate, including a 36 ms estimate for about 240 ms of replay on the held-out set. The next estimate rose to 220 ms. On the long queue both policies also stayed continuous, with median times of 9.945 and 9.950 s. There is no consistent speed advantage across workloads.
