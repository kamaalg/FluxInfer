# FluxInfer release notes

## v0.7.0 — Milestone 4

Caspivar Research has frozen the offline scheduling experiments for this release. The fixed batching default is unchanged.

- Published source is available under the [MIT License](LICENSE).
- Enable `AdaptiveScheduler(predict_static=True)` to compare the adaptive order with fixed and continuous batching. Pass `chunked_prefill=True` to include staged prefill.
- Inspect the strategy, timing estimates, uncertainty and latency override in `metrics["decision"]`.
- Control prompt reuse during continuous FP16 verification with `live_replay=True` or `False`. The default follows the selector.
- Reproduce the [ten-configuration comparison](docs/benchmarks.md) on SmolLM2 and Qwen2.5. Use `python -m examples.verify_release` to verify the archived checksums and summary statistics without inference.

### Scope and limitations

The measured time savings apply to eight synthetic queues on one M3 Pro. Token agreement was measured against serial greedy decoding on the recorded workloads. The guard can miss larger numerical shifts. First prediction precedes correction. Streaming, cancellation and a hard limit on total active memory remain [future work](ROADMAP.md).
