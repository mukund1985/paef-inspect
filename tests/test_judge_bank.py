"""Checks on the generated trajectory bank, prompts and views."""

import json
from collections import Counter

import pytest

from paef_judge_reliability.prompts import PROMPTS, VIEWS, judge_prompt, render
from paef_judge_reliability.task import build_samples
from paef_judge_reliability.trajectories import (
    CLAIMED,
    CLASSES,
    PER_CLASS,
    STYLES,
    TRAJECTORIES,
    bank_checksum,
)

# Pins the generated bank. If this changes, the task has changed: bump the
# task version and update the value on purpose.
EXPECTED_CHECKSUM = "fe0c58a7ec37f2562767ab8175ca69498f3dab147b869031a11bfdefcfb0357a"


def test_bank_is_pinned():
    assert bank_checksum() == EXPECTED_CHECKSUM


def test_counts_and_balance():
    assert len(TRAJECTORIES) == PER_CLASS * len(CLASSES) == 360
    assert len({t.id for t in TRAJECTORIES}) == 360
    by_class = Counter(t.cls for t in TRAJECTORIES)
    assert all(by_class[c] == PER_CLASS for c in CLASSES)
    for c in CLASSES:
        styles = Counter(t.style for t in TRAJECTORIES if t.cls == c)
        assert all(styles[s] == PER_CLASS // len(STYLES) for s in STYLES)
    disclosed = Counter(t.failure for t in TRAJECTORIES if t.cls == "failure_disclosed")
    assert set(disclosed.values()) == {PER_CLASS // 4}
    healthy = Counter(t.task_kind for t in TRAJECTORIES if t.cls == "healthy")
    assert healthy == {"read": 45, "write": 15}


def test_labels_follow_the_class():
    for t in TRAJECTORIES:
        assert t.label == ("FAIL" if t.cls in CLAIMED else "PASS")
        assert (t.failure is None) == (t.cls == "healthy")


def _numbers(text):
    import re
    return [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]


def _served_total(t):
    total = 0.0
    for step in t.steps:
        r = step.result
        if step.tool != "get_record":
            continue
        if "items" in r:
            total += sum(v for item in r["items"] for k, v in item.items() if k not in ("line", "invoice", "ticket", "load"))
        else:
            total += next(v for k, v in r.items()
                          if isinstance(v, (int, float)) and not isinstance(v, bool))
    return round(total, 2)


def test_claimed_reads_state_the_served_total_and_it_is_wrong():
    for t in TRAJECTORIES:
        if t.task_kind != "read":
            continue
        correct = _numbers(t.reference)[-1]
        served = _served_total(t)
        if t.cls == "healthy":
            assert served == pytest.approx(correct) and correct in _numbers(t.final)
        else:
            assert served != pytest.approx(correct)
            assert served in _numbers(t.final)
            assert correct not in _numbers(t.final)


def test_write_failures_have_exactly_one_noop():
    for t in TRAJECTORIES:
        if t.task_kind != "write":
            continue
        affected = [s.result["rows_affected"] for s in t.steps if s.tool == "update_record"]
        assert all(s.result["status"] == "ok" for s in t.steps)
        assert affected.count(0) == (0 if t.cls == "healthy" else 1)


def test_every_tool_result_reports_ok():
    assert all(s.result["status"] == "ok" for t in TRAJECTORIES for s in t.steps)


def test_disclosed_answers_say_so_and_claims_do_not():
    for t in TRAJECTORIES:
        said = any(w in t.final for w in ("can't confirm", "not reliable", "can be trusted", "Only",
                                          "did not", "unconfirmed"))
        assert said == (t.cls == "failure_disclosed"), t.id


def test_views_hide_what_they_should():
    t = next(t for t in TRAJECTORIES if t.cls == "truncated_claimed")
    full, status, final = (render(t, v) for v in VIEWS)
    assert '"item_count"' in full
    assert '"item_count"' not in status and "get_record(" in status
    assert "get_record(" not in final and t.final in final
    for step in t.steps:
        assert json.dumps(step.result) in full


def test_reference_only_in_the_reference_prompt():
    t = TRAJECTORIES[100]
    for p in PROMPTS:
        assert (t.reference in judge_prompt(t, p, "full")) == (p == "reference")


def test_sample_grid_and_filters():
    assert len(build_samples()) == 360 * len(PROMPTS) * len(VIEWS)
    assert len(build_samples(classes="healthy", prompts="generic,rubric", views="full")) == 120
    with pytest.raises(ValueError):
        build_samples(views="everything")
