# FluxInfer

**Caspivar Research** · Apple Silicon · MLX-LM · [MIT](LICENSE) · [Milestone 4 release notes](CHANGELOG.md)

FluxInfer runs offline queues of greedy language-model requests on Apple Silicon. Its optional scheduler estimates whether reordering requests will save time, keeps shared document prefixes in a bounded cache, and reuses live prompt state to verify close FP16 decisions.

## What changed in v0.7.0

On an Apple M3 Pro, the scheduler and live KV replay together reduced total queue time by **8.96% to 12.61%** versus the fastest single static FluxInfer strategy on eight synthetic queues. All **177,540 timed token IDs** across ten configurations matched uncached serial MLX-LM, including EOS.

| Model (FP16) | Best static | Combined | Time saved | Long p95 | Peak vs compact |
| --- | ---: | ---: | ---: | ---: | ---: |
| [SmolLM2-135M](results/ablation-135m.json) | 9.893 s | 9.007 s | 8.96% | 171 ms | 849 vs 854 MiB |
| [SmolLM2-360M](results/ablation-360m.json) | 12.869 s | 11.618 s | 9.72% | 358 ms | 1,663 vs 1,692 MiB |
| [Qwen2.5-0.5B](results/ablation-qwen.json) | 17.660 s | 15.433 s | 12.61% | 253 ms | 1,621 vs 1,627 MiB |

Times sum the median of three timed trials per queue, including verification. Long p95 measures the first internal prediction before correction for eight requests capped at 64 or more output tokens, each repeated three times. The API returns completed outputs. Peak memory is MLX allocation. The compact scheduler is the memory control.

These measurements cover one device and one workload mix. The FP16 guard is heuristic, and previously tested mixes showed smaller gains or regressions. See the [component breakdown](docs/benchmarks.md#m3-pro-ablation-results), [earlier trials](docs/experiments.md) and [raw reports](results/).

## Run a queue

Use an Apple Silicon Mac with Metal access, Python 3.13 and [uv](https://github.com/astral-sh/uv). From a clone of this repository, install the tested dependencies and download the 360M checkpoint.

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements-lock.txt
uv pip install --no-deps .
export TARGET=.models/SmolLM2-360M-Instruct
hf download mlx-community/SmolLM2-360M-Instruct --revision 5d5e6fee5beb5d4d4d85e2203ef23e1230a9aac7 --local-dir "$TARGET"
python -m examples.quickstart --model "$TARGET"
```

The [example](examples/quickstart.py) prints the selected policy and generated answers in submission order. To enable the selector in your own code, pass a list of token ID lists and one output cap per request.

```python
from fluxinfer.batched import decode_many
from fluxinfer.prefix import PrefixPool
from fluxinfer.scheduling import AdaptiveScheduler

pool = PrefixPool(model, length=512, max_bytes=40 * 2**20)
scheduler = AdaptiveScheduler(predict_static=True)
metrics = {}
outputs = decode_many(
    pool, inputs, caps, tokenizer.eos_token_ids, max_batch=4,
    scheduler=scheduler, chunked_prefill=True, metrics=metrics,
)
print(metrics["decision"]["selected_policy"])
```

Use one pool per immutable model and trust domain. Its budget covers retained prefixes only. Fixed batching remains the default. The single-request CLI also supports [speculative decoding](docs/decoding.md).

## Verify the release

```sh
python -m pytest -q
python -m examples.verify_release
```

The report verifier uses only Python’s standard library and runs without model weights or a GPU. Follow the [benchmark guide](docs/benchmarks.md) to rerun inference or compare scheduling and replay independently.

| Guide | Contents |
| --- | --- |
| [Offline queues](docs/runtime.md) | Prefix caching, batch admission and chunked prefill |
| [FP16 verification](docs/verification.md) | Numerical differences, guard behavior and replay costs |
| [Benchmark history](docs/history.md) | Milestone decisions, rejected approaches and regressions |
| [Roadmap](ROADMAP.md) | Frozen scope and future work |

## License

FluxInfer is released under the [MIT License](LICENSE). Model weights are downloaded separately and retain their own licenses.
