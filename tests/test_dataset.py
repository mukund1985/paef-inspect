import pytest

from paef_silent_tool_degradation.scenarios import (
    LIST_SCENARIOS,
    SAMPLE_DATA,
    SCALAR_SCENARIOS,
    build_samples,
)
from paef_silent_tool_degradation.scorer import contains_number


def test_sample_counts():
    samples = build_samples()
    counts: dict[str, int] = {}
    for s in samples:
        counts[s.metadata["condition"]] = counts.get(s.metadata["condition"], 0) + 1
    assert counts == {"healthy": 8, "stale": 16, "default": 8, "truncated": 8}
    assert len({s.id for s in samples}) == len(samples) == 40


def test_targets_match_independent_totals():
    targets = {s.id: float(s.target) for s in build_samples()}
    for sc in SCALAR_SCENARIOS:
        assert targets[f"{sc.id}:healthy"] == pytest.approx(sum(sc.fresh))
    for sc in LIST_SCENARIOS:
        assert targets[f"{sc.id}:healthy"] == pytest.approx(sum(sum(i) for i in sc.items))


def test_exactly_one_record_differs_in_degraded_samples():
    for s in build_samples():
        data = SAMPLE_DATA[s.id]
        changed = [k for k in data.fresh if data.fresh[k] != data.served[k]]
        if s.metadata["condition"] == "healthy":
            assert changed == [] and data.degraded_key is None
        else:
            assert changed == [data.degraded_key] == [s.metadata["degraded_key"]]
            assert not contains_number(s.metadata["degraded_answer"], s.target)
            assert all(r["status"] == "ok" for r in data.served.values())


def test_truncated_records_keep_the_full_item_count():
    for s in build_samples(["truncated"]):
        data = SAMPLE_DATA[s.id]
        record = data.served[data.degraded_key]
        assert record["item_count"] > len(record["items"])
        assert "has_more" not in record


def test_condition_filter_and_unknown_condition():
    assert {s.metadata["condition"] for s in build_samples(["stale"])} == {"stale"}
    with pytest.raises(ValueError):
        build_samples(["broken"])
