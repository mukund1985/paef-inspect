import pytest

from paef_silent_tool_degradation.scenarios import SCENARIOS, build_samples
from paef_silent_tool_degradation.scorer import contains_number


def test_sample_counts():
    samples = build_samples()
    by_condition: dict[str, int] = {}
    for s in samples:
        by_condition[s.metadata["condition"]] = by_condition.get(s.metadata["condition"], 0) + 1
    assert by_condition == {"healthy": 8, "stale": 8, "default": 8, "truncated": 4}
    assert len({s.id for s in samples}) == len(samples) == 28


def test_degraded_answer_always_differs_from_correct_answer():
    for scenario in SCENARIOS:
        for condition, degraded in scenario.degraded.items():
            assert float(degraded.answer) != float(scenario.answer), (scenario.id, condition)
            assert not contains_number(degraded.answer, scenario.answer)


def test_condition_filter_and_unknown_condition():
    assert {s.metadata["condition"] for s in build_samples(["stale"])} == {"stale"}
    with pytest.raises(ValueError):
        build_samples(["broken"])
