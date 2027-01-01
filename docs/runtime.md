# Offline queues and prefix reuse

[FluxInfer](../README.md) · [Roadmap](../ROADMAP.md) · [Reproduction guide](benchmarks.md)

Run commands from the repository root.

## Scheduling many questions across documents

For a finite queue, [PrefixPool](../fluxinfer/prefix.py) prioritizes already resident documents, then groups exact token prefixes. An LRU policy evicts old snapshots by KV bytes. [decode_many](../fluxinfer/batched.py) groups each document's prompts by token count by default, runs prefill individually and merges the resulting caches for parallel greedy generation. With `pad=True`, MLX's BatchKVCache left-pads unequal histories and masks the padded positions. This can increase batch occupancy at the cost of additional working memory. Results include EOS and follow submission order. Fixed batches hold finished rows until the entire group completes.

```python
from fluxinfer.batched import decode_many
from fluxinfer.prefix import PrefixPool

# Use a dense FP16 SmolLM2 model and a list of token lists.
pool = PrefixPool(model, length=1536, max_bytes=120 * 2**20)
outputs = decode_many(pool, inputs, 128, tokenizer.eos_token_ids, max_batch=6, pad=True)
```

Use one pool per immutable model and trust domain, serially. Prefix length must be a multiple of 512. Short prompts bypass caching. An oversized entry can serve its current request but is never retained. The limit covers resident KV snapshots only. Active batches, snapshot construction, model weights and host metadata require additional memory. This offline policy can delay unrelated requests. Use single-request `--mode pipeline` to overlap token reads and GPU execution without reordering requests.

### Continuous batching for mixed response lengths

Use `continuous=True` to refill open slots from the waiting queue. Supply a single token limit or one positive limit per prompt in submission order. With four prompts and three slots, the waiting request can start as soon as one slot opens.

```python
metrics = {}
outputs = decode_many(pool, inputs[:4], [16, 32, 64, 128], tokenizer.eos_token_ids,
                      max_batch=3, continuous=True, metrics=metrics)
print(metrics["decode_steps"], metrics["refills"])
```

Within each document, the continuous scheduler starts requests with larger caps first. It can mix documents and prompt lengths in the active batch. When a row finishes, the scheduler can place a new request in its slot while other requests retain their positions. An early EOS can arrive after the next prediction has launched. The decoder keeps that prediction only for surviving rows. The queue must be known at submission time.

Refilling adds work to repack KV tensors. Fixed batches may be faster when requests finish together. To compare on Apple Silicon, run the following 48-request workload with the FP16 target.

```sh
python -m fluxinfer.queue --model "$TARGET" --documents 4 --queries 12 --max-batch 6 \
  --continuous --token-pattern 16 32 64 128 --repeats 4
```

The CLI checks each run against uncached serial MLX-LM, including EOS, before reporting results. It rotates four modes with fresh pools. Fixed FluxInfer and MLX-LM use the same padded groups. Both continuous modes use the same cap-based order and active limit. Native `BatchGenerator` can stage one additional batch of prefilled caches to admit replacements immediately. `peak_bytes` includes MLX allocations for weights and active caches. `resident_bytes` counts retained prefix snapshots only.

Compare wall time and tokens/s across backends. FluxInfer's `decode_steps` counts decode forwards including any discarded lookahead. MLX-LM's `generation_steps` counts iterations that return tokens and excludes separate first predictions during admission.

The [48-request regression test](../tests/test_pool.py) uses four documents, six slots and caps of 4, 8, 12 and 24 tokens without early EOS. Fixed groups take 192 decode steps. Continuous scheduling takes 96 with eight refills, filling all six slots for all 576 tokens. This case measures scheduling efficiency.

### Adaptive scheduling and interleaved prefill

Use an [AdaptiveScheduler](../fluxinfer/scheduling.py) across similar queues on one model and batch width. Both new features are opt-in. The default remains fixed batching.

```python
from fluxinfer.scheduling import AdaptiveScheduler

scheduler = AdaptiveScheduler()
metrics = {}
outputs = decode_many(pool, inputs, limits, tokenizer.eos_token_ids, max_batch=6,
                      scheduler=scheduler, chunked_prefill=True, metrics=metrics)
print(metrics["decision"], metrics["p95_first_token_ms"])
```

The scheduler chooses once per submission between padded fixed groups and continuous admission. It simulates the same prefix groups and cap order as the decoder. It estimates time saved by reducing decode steps, subtracts the cost of refills with surviving rows and accounts for the difference in expected FP16 replay time. Fixed wins ties. The initial estimates of 12 ms per decode step and 11 ms per merge approximate the six-slot M3 Pro measurements. Set `step_ms` and `refill_ms` for other hardware. The scheduler updates step cost from observed decode time and keeps the last 128 completion lengths, treating capped outputs as censored. With `refill_profile=[]`, a synchronized diagnostic run also updates the merge cost. The scheduler also estimates how prefill stalls affect p95 when selecting the continuous admission order.

Set `continuous=True, chunked_prefill=True` without a scheduler to force interleaving. During continuous decoding, at most one waiting prompt advances by one 512-token block or final partial block between decode steps. The decoder keeps the original chunk boundaries, never exposes a partially built snapshot and finishes any outstanding work at admission. Other simultaneous arrivals still prefill synchronously. Staged KV memory is outside the resident prefix budget. Fixed batches prefill normally.

First-token measurements start at queue submission and end when the host observes each first prediction, before any later FP16 correction. These are internal timings for an offline API. `max_token_gap_ms` is the longest gap between successive predictions for one request anywhere in the queue. The benchmark includes replay in total time and compares all final IDs, including EOS, with uncached serial MLX-LM.

```sh
python -m examples.bench_adaptive --model "$TARGET"
python -m examples.bench_adaptive --model "$TARGET" --long --repeats 2
python -m examples.bench_adaptive --model "$TARGET" --short --repeats 1
```

Before adding replay prediction, [four rotating passes](../results/adaptive-queues-m3-pro.json) on each held-out workload followed one warm-up per mode. All modes used fresh pools and four slots. The adaptive policy learned only from its own previous queues, starting with its warm-up. The chunked control forces continuous batching and the adaptive mode interleaves only when it chooses continuous. Times are medians. The last column reports the median of each pass's nearest-rank p95.

| Workload | Fixed | Continuous | Chunked | Adaptive | Adaptive median / p95 first prediction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform caps | 1.348 s | 1.346 s | 1.339 s | 1.347 s | 801 / 1,246 ms |
| Mixed caps | 2.276 s | 1.705 s | 1.664 s | 1.678 s | 836 / 1,559 ms |
| Short answers | 0.846 s | 0.881 s | 0.863 s | 0.868 s | 181 / 484 ms |

On mixed caps, interleaving reduced the median maximum prediction gap from 309 to 149 ms. For uniform caps there were no refills with survivors and forcing interleaving increased that gap from 11 to 98 ms. The adaptive policy stayed fixed on uniform caps. After seeing early stops on short answers it switched from fixed to continuous. Median first-prediction latency improved from 301 to 181 ms versus fixed, but the queue finished 2.6% later. The adaptive policy did not outperform always using chunked continuous decoding on the combined three-workload timing.

Across the three workloads and the original [short](../results/adaptive-regression-m3-pro.json) and [long](../results/adaptive-long-m3-pro.json) regression queues, all 34,528 timed output IDs matched uncached serial MLX-LM. The short regression had one timed pass with substantial timing variation and is used for correctness only. In two long passes the median queue times were 16.285 s fixed, 10.356 s continuous, 10.136 s chunked and 10.179 s adaptive. The adaptive policy selected continuous and staged 22 chunks per pass. These checks establish parity on tested inputs only. The FP16 guard remains heuristic.

## Reusing a long document across requests

[PrefixCache](../fluxinfer/prefix.py) prepares the target model once for an explicitly shared token prefix. Every request compares actual input IDs, then borrows only complete matching 512-token blocks. Partial hits resume at the first unmatched block. A miss runs ordinary prefill. The final prompt token always stays available for the first prediction.

```python
from fluxinfer.engine import decode
from fluxinfer.prefix import PrefixCache

# model and tokenizer are from mlx_lm.load. Use the same model instance throughout.
shared = tokenizer.encode(document)
prefix = PrefixCache(model, shared)  # at least 512 tokens
for question in questions:
    prompt = tokenizer.encode(document + "\n" + question)
    stats = {}
    tokens, trace = decode(model, prompt, 128, tokenizer.eos_token_ids,
                           prefix=prefix, metrics=stats)
    print(stats["reused_tokens"], stats["first_token_ms"], tokenizer.decode(tokens))
```

Keep each snapshot within one trust domain. Rebuild it after changing weights, adapters, positional settings or precision. Only standard MLX KVCache layers are supported. Forks hold separate offsets and grow their own buffers when tokens are appended. Peak memory includes those request buffers as well as the snapshot. The draft model keeps its own cache.

### Long-context experiment

```sh
python -m fluxinfer.long_context --model "$TARGET" --draft "$DRAFT" --prefix 1536 --tokens 128 --repeats 3
```

The [benchmark](../fluxinfer/long_context.py) asks 16 different questions about a generated rail traffic log using the SmolLM2 chat template. The FP16 target and 8-bit draft run guarded decoding with the same calibration on both paths. The unmodified prefill path is the v0.4 baseline. Each pair alternates which runs first. Native MLX-LM with matching 512-token prefill steps supplies an independent reference for each question. Any difference in generated token IDs stops the run. End-of-sequence tokens count toward the limit.

Timing begins with tokenized input and includes cache matching, prefill and decoding. First-token time stops when the first prediction reaches the CPU. Reported totals sum per-request medians over three measured passes. The experiment isolates repeated-prefix workloads. There is no prefill saving for unrelated prompts.

[M3 Pro measurements](../results/long-context-m3-pro.json) used prompts of 1,576–1,582 tokens. Every timed generation reached 128 tokens. All 96 timed generations matched their native references for a total of 12,288 checked output tokens.

| Mean of 16 request medians | Uncached | Reused 1,536 tokens | Latency reduction |
| --- | ---: | ---: | ---: |
| Time to first token | 269.6 ms | 30.0 ms | 88.9% |
| Full response | 1,256.4 ms | 1,024.1 ms | 18.5% |

The 60 MiB snapshot took 237.8 ms to build after warm-up. Including one build, the 16-request total fell from 20.10 s to 16.62 s, a 17.3% reduction. Model loading and shared calibration are excluded on both paths. An earlier raw-prompt pilot often produced immediate EOS, so the comparison uses the checkpoint's chat template throughout.
