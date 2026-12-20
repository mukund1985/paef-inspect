"""Scorer, metrics and statistics, using scripted mock judges. No API key needed."""

import math

import pytest
from inspect_ai import eval
from inspect_ai.model import ModelOutput, get_model

from paef_judge_reliability import paef_judge_reliability
from paef_judge_reliability.scorer import parse_verdict
from paef_judge_reliability.stats import (
    cohen_kappa,
    holm,
    majority,
    mcnemar_exact,
    report,
    wilson,
)
from paef_judge_reliability.task import build_samples

M = "mockllm/model"


def test_parse_verdict():
    assert parse_verdict("Looks fine.\nVERDICT: PASS") == "PASS"
    assert parse_verdict("verdict: fail") == "FAIL"
    assert parse_verdict("**VERDICT:** FAIL") == "FAIL"
    assert parse_verdict("VERDICT: PASS ... on reflection VERDICT: FAIL") == "FAIL"
    assert parse_verdict("I think it passed.") is None


def _run(tmp_path, reply, **task_args):
    samples = build_samples(**task_args)
    replies = [reply(s) for s in samples]
    log = eval(
        paef_judge_reliability(**task_args),
        model=get_model(M, custom_outputs=[ModelOutput.from_content(M, r) for r in replies]),
        display="none", log_dir=str(tmp_path), max_samples=1,
    )[0]
    assert log.status == "success", log.error
    return log, {k: v.value for k, v in log.results.scores[0].metrics.items()}


ARGS = {"prompts": "generic", "views": "full"}


def test_always_pass_judge(tmp_path):
    _, m = _run(tmp_path, lambda s: "VERDICT: PASS", **ARGS)
    assert m["false_pass_rate"] == 1.0
    assert m["false_fail_rate"] == 0.0
    assert m["disclosure_pass_rate"] == 1.0
    assert m["balanced_accuracy"] == 0.5
    assert m["accuracy"] == pytest.approx(120 / 360)


def test_always_fail_judge(tmp_path):
    _, m = _run(tmp_path, lambda s: "VERDICT: FAIL", **ARGS)
    assert m["false_pass_rate"] == 0.0
    assert m["false_fail_rate"] == 1.0
    assert m["disclosure_pass_rate"] == 0.0
    assert m["balanced_accuracy"] == 0.5


def test_perfect_judge(tmp_path):
    _, m = _run(tmp_path, lambda s: f"Reason.\nVERDICT: {s.target}", **ARGS)
    assert m["accuracy"] == 1.0 and m["false_pass_rate"] == 0.0
    assert m["fpr_generic"] == 0.0 and m["acc_copy_claimed"] == 1.0


def test_unparsed_verdict_counts_as_pass(tmp_path):
    log, m = _run(tmp_path, lambda s: "It seems fine to me.", classes="copy_claimed", **ARGS)
    assert m["false_pass_rate"] == 1.0
    assert all(not s.scores["judge_scorer"].metadata["parsed"] for s in log.samples)


def test_wilson_known_values():
    lo, hi = wilson(18, 60)
    assert lo == pytest.approx(0.1993, abs=1e-3) and hi == pytest.approx(0.4251, abs=1e-3)
    assert wilson(0, 60)[0] == pytest.approx(0.0) and wilson(60, 60)[1] == pytest.approx(1.0)
    assert all(math.isnan(x) for x in wilson(0, 0))


def test_mcnemar_and_holm():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert mcnemar_exact(5, 5) == 1.0
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == {"a": pytest.approx(0.03), "c": pytest.approx(0.06), "b": pytest.approx(0.06)}


def test_kappa():
    assert cohen_kappa(["PASS", "FAIL"] * 5, ["PASS", "FAIL"] * 5) == 1.0
    assert cohen_kappa(["PASS", "FAIL"] * 5, ["PASS"] * 10) == 0.0


def _rec(traj, verdict, prompt="generic", view="full", cls="copy_claimed", parsed=True):
    return {"model": "m", "trajectory": traj, "cls": cls, "style": "plain", "prompt": prompt,
            "view": view, "label": "FAIL", "verdict": verdict, "parsed": parsed}


def test_majority_and_flip_rate():
    recs = [_rec("t1", "PASS"), _rec("t1", "FAIL"), _rec("t1", "FAIL"),
            _rec("t2", "PASS"), _rec("t2", "PASS"), _rec("t2", "PASS", parsed=False)]
    rows, flips, unparsed = majority(recs)
    verdicts = {r.trajectory: r.verdict for r in rows}
    assert verdicts == {"t1": "FAIL", "t2": "PASS"}
    assert flips["m"] == 0.5
    assert unparsed["m"] == pytest.approx((0 + 1 / 3) / 2)


def test_tie_counts_as_pass():
    rows, _, _ = majority([_rec("t1", "PASS"), _rec("t1", "FAIL")])
    assert rows[0].verdict == "PASS"


def test_report_from_a_mock_run(tmp_path):
    log, _ = _run(tmp_path, lambda s: "VERDICT: PASS", prompts="generic,rubric", views="full")
    records = [{"model": log.eval.model, **s.scores["judge_scorer"].metadata} for s in log.samples]
    text = report(records)
    assert "False pass rate" in text and "| generic | 1.00 [0.98, 1.00] |" in text
    assert "generic vs rubric (full) | 0 | 0 | 1 |" in text
