# FluxInfer roadmap

**Caspivar Research · v0.7.0** · [Project overview](README.md) · [Experiment history](docs/history.md)

FluxInfer studies when an inference runtime can save time after accounting for verification, cache movement and scheduling. The reference is the target model’s uncached greedy output, including EOS, in submission order.

## Frozen scope

| Milestone | Status | Evidence |
| --- | --- | --- |
| 1. FP16 agreement | Complete on the regression queues | [Failures, corrections and validation](docs/verification.md#fp16-batch-verification) |
| 2. Replay cost | Complete | [Layer-ordered verification](docs/verification.md#replay-in-layer-order) |
| 3. Continuous batching and KV reuse | Complete | [Refill measurements](docs/verification.md#milestone-3-measurements-on-m3-pro) |
| 4. Adaptive scheduling | Frozen at v0.7.0 | [Three-model ablation](docs/benchmarks.md#m3-pro-ablation-results) |

Milestone 4 covers offline greedy queues, chunked prefill, optional schedule selection and live KV replay. The selector stays opt-in. Preserve the frozen reports when testing other devices, workloads or policies. Use new result filenames and record regressions as well as improvements.

## Next milestones

### 5. Account for replay before speculating

On the [FP16 code case](results/guarded-fp16-m3-pro.json), guarded decoding accepted 4 of 20 proposals and replayed 22 tokens. Median latency was 384.9 ms versus 236.1 ms for native decoding. The copy and repetition cases benefited from speculation.

Add a direct pipelined greedy control and synchronize the native generation stream before stopping each timer. Estimate the chance and cost of replay by precision, context length and draft source. Use those estimates to reject expensive proposals before verification. Preserve near-tie checks and keep the last trusted sequential cache position until replay completes. Compare code, JSON, prose, repetition and copying separately.

### 6. Bound memory for active requests

[PrefixPool](fluxinfer/prefix.py) bounds retained snapshots. Add a separate estimate for active history, padding, prefill buffers and temporary copies. Admit fewer requests when their projected peak would exceed the configured limit. Compare estimated and observed peaks under long prompts, uneven lengths and rapid eviction. Verify that even a single oversized request has explicit handling.

### 7. Support live arrivals

Add request insertion, cancellation and a stream of generated tokens. Interleave bounded prefill chunks with decoding, then raise the priority of requests that have waited too long. Test burst arrivals, long prompts alongside short ones, and cancellation during refill. Track p95 time to first token, inter-token gaps, throughput and memory after cancellation.

## Evidence required for a speed claim

Use the same model, precision, inputs, token limits, active batch cap and resident cache budget across backends. Record warm-up and timed runs separately. Check each output against uncached serial generation. Report the first divergent request and token when a run fails. Keep CPU scheduling measurements, decode-step counts and Metal throughput separate.
