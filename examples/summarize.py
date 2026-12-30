"""Compare paired request medians, preserving the native mode in each report."""
import json
from pathlib import Path
import sys


def summarize(report):
    cases = list(report["cases"].values())
    modes = cases[0]["median_ms"]
    baseline = sum(c["median_ms"]["native"] for c in cases)
    for mode in modes:
        elapsed = sum(c["median_ms"][mode] for c in cases)
        wins = sum(c["median_ms"][mode] < c["median_ms"]["native"] for c in cases)
        replays = sum(any(s["replayed_tokens"] for s in c["samples"][mode]) for c in cases)
        print(f"{mode:12} {elapsed:8.1f} ms   {baseline/elapsed:.3f}x   "
              f"{wins}/{len(cases)} wins   {replays} prompts with replay")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(name)
        summarize(json.loads(Path(name).read_text()))
