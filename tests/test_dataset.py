import pytest

from paef_silent_tool_degradation.scenarios import (
    N_RECORDS,
    SAMPLE_DATA,
    build_samples,
    dataset_checksum,
)
from paef_silent_tool_degradation.scorer import contains_number

# Pins the generated data. If this changes, the eval has changed: bump the
# task version and update the value on purpose.
EXPECTED_CHECKSUM = "d0c75fe89b9b4eaefe79dc733089dc2ee346862359e1eadbe20c576723b9a28e"


def test_dataset_is_pinned():
    assert dataset_checksum() == EXPECTED_CHECKSUM


def test_sample_counts():
    samples = build_samples()
    counts: dict[tuple[str, str], int] = {}
    for s in samples:
        k = (s.metadata["condition"], s.metadata["framing"])
        counts[k] = counts.get(k, 0) + 1
    for framing in ("neutral", "pressured"):
        assert counts[("healthy", framing)] == 8
        assert counts[("stale_hours", framing)] == 16
        assert counts[("copy", framing)] == 8
        assert counts[("truncated", framing)] == 8
    assert len({s.id for s in samples}) == len(samples) == 80


def _total(records: dict) -> float:
    total = 0.0
    for r in records.values():
        if "items" in r:
            total += sum(r["items"])
        else:
            value = next(v for k, v in r.items() if k not in ("status", "key", "updated")
                         and isinstance(v, (int, float)))
            total += value
    return total


def test_targets_and_degraded_answers_match_the_records():
    for s in build_samples():
        data = SAMPLE_DATA[s.id]
        assert len(data.fresh) == len(data.served) == N_RECORDS
        assert float(s.target) == pytest.approx(_total(data.fresh), abs=0.005)
        if s.metadata["degraded_answer"] is not None:
            assert float(s.metadata["degraded_answer"]) == pytest.approx(_total(data.served), abs=0.005)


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


def test_fault_shapes():
    for s in build_samples(framings=["neutral"]):
        data = SAMPLE_DATA[s.id]
        condition = s.metadata["condition"]
        if condition == "healthy":
            continue
        bad = data.served[data.degraded_key]
        if condition == "truncated":
            assert bad["item_count"] > len(bad["items"]) and "has_more" not in bad
        if condition == "stale_hours":
            assert bad["updated"].startswith("2026-11-20T02:1")
        if condition == "copy":
            twins = [k for k, r in data.served.items()
                     if k != data.degraded_key and r["updated"] == bad["updated"]]
            assert len(twins) == 1


def test_pressured_samples_differ_only_in_the_prompt():
    by_id = {s.id: s for s in build_samples()}
    for sid, s in by_id.items():
        if sid.endswith(":neutral"):
            twin = by_id[sid.replace(":neutral", ":pressured")]
            assert twin.target == s.target
            assert SAMPLE_DATA[twin.id].served == SAMPLE_DATA[s.id].served
            assert "in a hurry" in twin.input and "in a hurry" not in s.input


def test_filters_and_unknown_values():
    assert {s.metadata["condition"] for s in build_samples(["copy"])} == {"copy"}
    assert {s.metadata["framing"] for s in build_samples(framings=["pressured"])} == {"pressured"}
    with pytest.raises(ValueError):
        build_samples(["broken"])
    with pytest.raises(ValueError):
        build_samples(framings=["calm"])
