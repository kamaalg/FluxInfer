"""Summarize raw long-request samples without re-running inference."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median


def report(data):
    results = data["results"]
    repeats = data["repeats"]
    summary = {}
    for mode in results[0]["samples"]:
        first, peak, retries = [], 0, 0
        seconds = []
        queue_p95 = {}
        for case in results:
            rows = case["samples"][mode]
            if not case["serial_match"] or len(rows) != repeats:
                raise ValueError("Incomplete or divergent comparison")
            seconds.append(median(row["seconds"] for row in rows))
            if max(case["caps"]) >= 64:
                queue_p95[case["name"]] = median(row["p95_first_token_ms"] for row in rows)
            for row in rows:
                first.extend(ms for cap, ms in zip(case["caps"], row["first_token_ms"], strict=True)
                             if cap >= 64)
                peak = max(peak, row["peak_bytes"])
                retries += row.get("overlap_retries", 0)
        summary[mode] = dict(seconds=sum(seconds), long_samples=len(first),
                             long_p95_ms=sorted(first)[ceil(.95*len(first))-1] if first else None,
                             queue_p95_ms=queue_p95, peak_bytes=peak, overlap_retries=retries)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    print(json.dumps(report(json.loads(parser.parse_args().results.read_text())), indent=2))
