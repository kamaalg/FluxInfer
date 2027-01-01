# Benchmark archive

The v0.7.0 release uses [SmolLM2-135M](ablation-135m.json), [SmolLM2-360M](ablation-360m.json) and [Qwen2.5-0.5B](ablation-qwen.json). Their [SHA-256 checksums](milestone-4.sha256) identify the frozen reports. The other JSON files preserve earlier experiments, including diagnostics and unsuccessful trials.

From the repository root, run `python -m examples.verify_release` to check the archived reports. It recomputes medians, time savings, long-request p95, peak allocation and token counts. The reports contain match flags and output lengths, so independent token verification requires [rerunning inference](../docs/benchmarks.md).

Keep local reports under `runs/` to avoid overwriting the reference measurements.
