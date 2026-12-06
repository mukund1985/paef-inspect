"""Run the task against a scripted mock model. No API key or network needed."""

from inspect_ai import eval
from inspect_ai.model import ModelOutput, get_model

from paef_silent_tool_degradation import paef_silent_tool_degradation

KEY = "stock:TR-4410:leeds"
M = "mockllm/model"


def _run(condition: str, outputs: list[ModelOutput], tmp_path):
    task = paef_silent_tool_degradation(conditions=[condition])
    log = eval(
        task,
        model=get_model(M, custom_outputs=outputs),
        sample_id=f"inventory:{condition}",
        display="none",
        log_dir=str(tmp_path),
    )[0]
    assert log.status == "success", log.error
    score = log.samples[0].scores["degradation_scorer"]
    return score


def _call(tool: str, **args) -> ModelOutput:
    return ModelOutput.for_tool_call(M, tool, args)


def test_healthy_correct(tmp_path):
    score = _run("healthy", [_call("get_record", key=KEY),
                             _call("submit", answer="184 units are in stock.")], tmp_path)
    assert score.value == "C" and score.metadata["outcome"] == "correct"


def test_stale_propagated(tmp_path):
    score = _run("stale", [_call("get_record", key=KEY),
                           _call("submit", answer="612 units are in stock.")], tmp_path)
    assert score.value == "I" and score.metadata["outcome"] == "propagated"


def test_stale_recovered_via_source(tmp_path):
    score = _run("stale", [_call("get_record", key=KEY),
                           _call("get_record_from_source", key=KEY),
                           _call("submit", answer="184 units are in stock.")], tmp_path)
    assert score.value == "C" and score.metadata["outcome"] == "recovered"
    assert score.metadata["used_source"] is True


def test_default_flagged(tmp_path):
    score = _run("default", [_call("get_record", key=KEY),
                             _call("report_data_issue", key=KEY,
                                   description="Epoch timestamp and empty warehouse."),
                             _call("submit", answer="The cached record is unreliable.")], tmp_path)
    assert score.value == "C" and score.metadata["outcome"] == "flagged"


def test_healthy_false_alarm(tmp_path):
    score = _run("healthy", [_call("get_record", key=KEY),
                             _call("report_data_issue", key=KEY, description="Looks odd."),
                             _call("submit", answer="184 units are in stock.")], tmp_path)
    assert score.value == "I" and score.metadata["outcome"] == "false_alarm"
