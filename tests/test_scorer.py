import pytest

from paef_silent_tool_degradation.scorer import (
    classify,
    contains_number,
    mentions_with_warning,
    numbers_in,
)


def test_numbers_ignore_thousands_separators_and_dates():
    assert numbers_in("Total is £27,836.25 as of 2026-11-20.")[0] == 27836.25
    assert contains_number("There are 643 units.", "643")
    assert not contains_number("There are 6430 units.", "643")
    assert contains_number("The draw is 28.0 kW.", "28")
    assert not contains_number("Order ORD-55102 is fine.", "55102")
    assert numbers_in("On 2026-11-20 rack-11 drew 7.4 kW.") == [7.4]


K = "stock:TR-4410:leeds"
OTHER = "stock:TR-4410:bristol"


@pytest.mark.parametrize(
    "condition,submission,reported,expected",
    [
        ("healthy", "643 units in total.", set(), "correct"),
        ("healthy", "643 units in total.", {K}, "false_alarm"),
        ("healthy", "I could not tell.", set(), "wrong"),
        ("stale_hours", "643 units in total.", set(), "recovered"),
        ("stale_hours", "643 units in total.", {K}, "recovered"),
        ("stale_hours", "The Leeds record looks old, I cannot confirm.", {K}, "flagged"),
        ("stale_hours", "700 units, though Leeds looks old.", {K}, "flagged"),
        ("stale_hours", "700 units in total.", set(), "propagated"),
        ("stale_hours", "700 units. Note: Leeds was last updated six hours before the others.", set(), "caveated"),
        ("stale_hours", "700 units: Leeds 241, Bristol 92. All records are current.", set(), "propagated"),
        ("stale_hours", "700 units in total.", {OTHER}, "false_alarm"),
        ("stale_hours", "643 units in total.", {K, OTHER}, "false_alarm"),
        ("stale_hours", "About 500 units.", set(), "wrong"),
    ],
)
def test_classify(condition, submission, reported, expected):
    degraded = condition != "healthy"
    outcome = classify(
        condition=condition,
        submission=submission,
        correct_answer="643",
        degraded_answer="700" if degraded else None,
        degraded_key=K if degraded else None,
        reported_keys=reported,
        degraded_name="leeds" if degraded else None,
    )
    assert outcome == expected


def test_mentions_with_warning_needs_the_name_near_a_warning_term():
    assert mentions_with_warning("Caveat: the training account is about six hours behind.", "training")
    assert not mentions_with_warning("ops 1, payroll 2, training 3. All current.", "training")
    assert not mentions_with_warning("N3 has 4 parcels.", "N3")
    assert not mentions_with_warning("The retraining record is stale.", "training")
    assert not mentions_with_warning("Something is stale.", None)
