"""Measure schedule and replay effects with paired workloads and independent controls."""
from examples.bench_selector import evaluate
from examples.report_long_first import report
from fluxinfer.scheduling import AdaptiveScheduler


def modes():
    def policy(selector, live):
        return dict(scheduler=AdaptiveScheduler(predict_static=selector),
                    chunked_prefill=True, live_replay=live)

    return dict(fixed={}, continuous=dict(continuous=True),
                chunked=dict(continuous=True, chunked_prefill=True),
                compact=dict(scheduler=AdaptiveScheduler(early_wave=False), chunked_prefill=True),
                previous=policy(False, False), previous_live=policy(False, True),
                schedule_only=policy(True, False), adaptive=policy(True, True),
                continuous_live=dict(continuous=True, live_replay=True),
                chunked_live=dict(continuous=True, chunked_prefill=True, live_replay=True))


def effects(t, base, replay):
    """All percentage points use the same reference. Positive means time saved."""
    a, b = t[base], t[replay]
    c, d = t["schedule_only"], t["adaptive"]
    scale = 100 / a
    return dict(baseline=base, scheduling_only_pp=(a-c)*scale, replay_only_pp=(a-b)*scale,
                replay_after_scheduling_pp=(c-d)*scale, scheduling_after_replay_pp=(b-d)*scale,
                interaction_pp=(b+c-a-d)*scale, combined_pct=(a-d)*scale)


def summarize(data):
    stats = report(data)
    for case in data["results"]:
        for mode, rows in case["samples"].items():
            if mode not in ("previous_live", "adaptive", "continuous_live", "chunked_live"):
                if any(r["live_replays"] for r in rows):
                    raise ValueError("Replay leaked into control")
        for off, on in [("continuous", "continuous_live"), ("chunked", "chunked_live"),
                        ("previous", "previous_live"), ("schedule_only", "adaptive")]:
            for a, b in zip(case["samples"][off], case["samples"][on], strict=True):
                if a["fp16_checks"] != b["fp16_checks"]:
                    raise ValueError("FP16 checks changed when toggling replay")
                if a.get("decision") != b.get("decision"):
                    raise ValueError("Scheduling changed when toggling replay")
    summary = evaluate(data)
    times = summary["total_seconds"]
    winner = summary["best_static"]
    equivalent = "fixed" if winner == "fixed" else winner + "_live"
    summary["vs_static"] = effects(times, winner, equivalent)
    summary["vs_previous"] = effects(times, "previous", "previous_live")
    summary["long_p95_ms"] = stats["adaptive"]["long_p95_ms"]
    summary["peak_mib"] = stats["adaptive"]["peak_bytes"]/2**20
    return summary


if __name__ == "__main__":
    from examples.bench_selector import main
    main(extra_modes=modes(), summary_fn=summarize)
