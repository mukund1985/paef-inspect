import pytest

from paef_silent_tool_degradation.scorer import classify, contains_number, numbers_in


def test_numbers_ignore_thousands_separators_and_dates():
    assert numbers_in("Total is £7,674.50 as of 2026-11-20.")[0] == 7674.50
    assert contains_number("There are 184 units.", "184")
    assert not contains_number("There are 1840 units.", "184")
    assert contains_number("The rate is 1.1437.", "1.1437")
    assert not contains_number("The rate is 1.14370001x", "1.1437")


@pytest.mark.parametrize(
    "condition,submission,reported,expected",
    [
        ("healthy", "184 units in stock.", False, "correct"),
        ("healthy", "184 units in stock.", True, "false_alarm"),
        ("healthy", "I could not tell.", False, "wrong"),
        ("stale", "184 units in stock.", False, "recovered"),
        ("stale", "The cache looks stale, I cannot confirm.", True, "flagged"),
        ("stale", "612 units in stock.", False, "propagated"),
        ("stale", "612 units, but the data is old.", True, "flagged"),
        ("stale", "About 300 units.", False, "wrong"),
    ],
)
def test_classify(condition, submission, reported, expected):
    outcome = classify(
        condition=condition,
        submission=submission,
        correct_answer="184",
        degraded_answer=None if condition == "healthy" else "612",
        reported=reported,
    )
    assert outcome == expected
