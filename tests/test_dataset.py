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
EXPECTED_CHECKSUM = "a9789e8a264ad5cf8b81310daab8556cd07447bfcd421d89770b50dce1c7f30a"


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


def _numbers(mapping: dict, skip: tuple[str, ...]) -> list[float]:
    return [v for k, v in mapping.items()
            if k not in skip and isinstance(v, (int, float)) and not isinstance(v, bool)]


def _total(records: dict) -> float:
    total = 0.0
    for r in records.values():
        if "items" in r:
            for item in r["items"]:
                label, value = list(item)  # first field numbers the item, second holds the amount
                total += item[value]
        else:
            (value,) = _numbers(r, skip=("status", "key", "updated"))
            total += value
    return total


def test_list_items_name_their_fields():
    for s in build_samples(framings=["neutral"]):
        for r in SAMPLE_DATA[s.id].served.values():
            if "items" in r:
                assert all(isinstance(i, dict) and len(i) == 2 for i in r["items"])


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
