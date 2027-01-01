"""Check the frozen Milestone 4 reports without importing MLX or running inference."""
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import median

from examples.report_long_first import report


ROOT = Path(__file__).resolve().parents[1]
STATIC = ("fixed", "continuous", "chunked")
MODES = {*STATIC, "compact", "previous", "previous_live", "schedule_only",
         "adaptive", "continuous_live", "chunked_live"}


def verify(data):
    results = data["results"]
    if (len({r["name"] for r in results}) != 8 or len(results) != 8
            or data["seed"] != 310719 or data["repeats"] != 3):
        raise ValueError("Unexpected queue set, seed or trial count")
    for r in results:
        if set(r["samples"]) != MODES or set(r["warmup"]) != MODES:
            raise ValueError(f"Incomplete controls in {r['name']}")
        for name, rows in r["samples"].items():
            if median(s["seconds"] for s in rows) != r["median_seconds"][name]:
                raise ValueError(f"Median mismatch in {r['name']} / {name}")
    stats = report(data)  # Checks serial-match flags and trial counts.
    summary = data["summary"]
    winner = min(STATIC, key=lambda m: stats[m]["seconds"])
    base = stats[winner]["seconds"]
    actual = stats["adaptive"]
    saved = 100 * (1 - actual["seconds"] / base)
    count = sum(sum(r["output_lengths"]) for r in results) * data["repeats"]
    if not (summary["best_static"] == winner
            and isclose(saved, summary["savings_vs_static_pct"])
            and actual["long_samples"] == 24
            and actual["long_p95_ms"] == summary["long_p95_ms"]
            and actual["peak_bytes"] / 2**20 == summary["peak_mib"]
            and count == summary["adaptive_tokens"]
            and count * len(MODES) == summary["timed_tokens"]):
        raise ValueError("Raw sample statistics disagree with the release summary")
    return saved, actual, count * len(MODES)


def main():
    total = 0
    for line in (ROOT / "results" / "milestone-4.sha256").read_text().splitlines():
        expected, name = line.split()
        raw = (ROOT / "results" / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")
        saved, stats, tokens = verify(json.loads(raw))
        print(f"{name}  {saved:.2f}% saved  {stats['long_p95_ms']:.1f} ms p95  "
              f"{stats['peak_bytes']/2**20:.1f} MiB")
        total += tokens
    if total != 177540:
        raise ValueError("Incomplete frozen benchmark set")
    print(f"Verified reports covering {total:,} timed IDs. Inference was not rerun.")


if __name__ == "__main__":
    main()
