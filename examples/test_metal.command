#!/bin/bash
# Run from a local macOS login session with access to the Metal device.
set -euo pipefail
cd "$(dirname "$0")/.."
python=.venv/bin/python
[[ -x "$python" ]] || python=../.venv/bin/python
model=.models/SmolLM2-360M-Instruct
[[ -f "$model/model.safetensors" ]] || model=../.models/SmolLM2-360M-Instruct
[[ -x "$python" && -f "$model/model.safetensors" ]] || {
    echo "Missing FluxInfer Python environment or local SmolLM2-360M-Instruct checkpoint."
    exit 1
}
mkdir -p results
out=$(mktemp -d results/metal-run-XXXXXX)
echo "FluxInfer results in $PWD/$out"
export HF_HUB_OFFLINE=1
check_metal() {
    "$python" -u - <<'PY'
from importlib.metadata import version
import mlx.core as mx
if not mx.metal.is_available() or mx.default_device().type != mx.gpu:
    raise SystemExit("MLX must have Metal as its default GPU backend.")
x = mx.arange(256, dtype=mx.float32).reshape(16, 16)
y = x @ x.T
mx.eval(y)
mx.synchronize()
if y[0, 0].item() != 1240:
    raise SystemExit("GPU matrix multiplication check failed")
print(mx.device_info()["device_name"], "Metal OK", "MLX", version("mlx"), "MLX-LM", version("mlx-lm"))
PY
}

benchmark() {
    local name="$1"
    shift
    echo "Starting $name with 48 requests. Computing uncached serial reference first."
    local rc=0
    "$python" -u -m fluxinfer.queue --model "$model" --documents 4 --queries 12 \
        --max-batch 6 --continuous --diagnose --inspect-scores "$@" > "$out/$name.tmp" || rc=$?
    [[ -s "$out/$name.tmp" ]] || return 1
    "$python" - "$out/$name.tmp" <<'PY' || return 1
import json, statistics, sys
with open(sys.argv[1]) as f:
    data = json.load(f)
if len(data["output_lengths"]) != 48:
    raise SystemExit("Incomplete validation")
print("Serial reference", sum(data["output_lengths"]), "tokens")
for mode, failure in data["failures"].items():
    print(f"{mode:20} MISMATCH on {len(failure['differences'])} requests, timings excluded")
    for d in failure["differences"]:
        if d.get("reproduced"):
            serial = d["serial_scores"]["margin"]
            batch = d["batch_scores"]["margin"]
            print(f"  request {d['request']} token {d['token']}  serial gap {serial:.6g}  batch gap {batch:.6g}")
        elif "reproduced" in d:
            print(f"  request {d['request']} token {d['token']} did not reproduce")
for mode, trials in data["samples"].items():
    if len(trials) != data["settings"]["repeats"] or mode in data["failures"]:
        raise SystemExit("Incomplete validation")
    seconds = statistics.median(t["seconds"] for t in trials)
    rate = trials[0]["output_tokens"] / seconds
    peak = max(t["peak_bytes"] for t in trials) / 2**20
    print(f"{mode:20} {seconds:7.3f} s  {rate:7.1f} tokens/s  {peak:7.1f} MiB peak")
PY
    if [[ "$rc" -ne 0 ]]; then
        mv "$out/$name.tmp" "$out/$name.diagnostic.json"
        return "$rc"
    fi
    mv "$out/$name.tmp" "$out/$name.json"
}

run_suite() {
    check_metal || return 1
    "$python" -m pytest -q tests || return 1
    local status=0
    benchmark short --prefix 512 --budget-mib 40 --token-pattern 4 8 12 24 --repeats 1 || status=1
    benchmark long --prefix 1536 --budget-mib 120 --token-pattern 16 32 64 128 --repeats 4 || status=1
    if [[ "$status" -ne 0 ]]; then
        echo "Benchmark failed. See $out/run.log for details."
        return "$status"
    fi
    echo "Metal tests complete. Results saved in $out"
}

run_suite 2>&1 | tee "$out/run.log"
