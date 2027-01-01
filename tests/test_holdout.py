import pytest

from examples.bench_holdout import assess, cases


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def encode(self, text, **kwargs):
        return list(text.encode())


@pytest.mark.parametrize("validation", [False, True])
def test_frozen_cases_cover_ten_long_requests(validation):
    rows = list(cases(Tokenizer(), 83147, validation))
    assert rows == list(cases(Tokenizer(), 83147, validation))
    assert len({r[0] for r in rows}) == 8
    assert sum(cap >= 64 for *_, caps in rows for cap in caps) == 10
    for _, _, width, prompts, caps in rows:
        assert len(prompts) == len(caps) > width
        assert len(set(map(tuple, prompts))) == len(prompts)


def test_holdout_gates_do_not_pool_models_or_count_short_rows():
    times = dict(fixed=1.2, continuous=1.1, chunked=1., previous=.90, adaptive=.94)
    samples = {k: [dict(seconds=t, first_token_ms=[525, 900], p95_first_token_ms=900,
                        peak_bytes=100 if k == "previous" else 101)] for k, t in times.items()}
    row = dict(samples=samples, median_seconds=times, name="case", serial_match=True,
               output_lengths=[28, 1], caps=[64, 8])
    data = dict(results=[row], repeats=1)
    summary = assess(data)
    assert summary["adaptive_tokens"] == 29
    assert summary["timed_tokens"] == 145
    assert summary["saves_at_least_five_pct"]
    assert not summary["within_compact_peak"]
    assert not summary["below_525_ms"]
    samples["adaptive"][0]["first_token_ms"][0] = 524
    assert assess(data)["below_525_ms"]
    row["serial_match"] = False
    with pytest.raises(ValueError):
        assess(data)
