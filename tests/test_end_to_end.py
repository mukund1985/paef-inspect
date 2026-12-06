"""Run the task against a scripted mock model. No API key or network needed."""

from inspect_ai import eval
from inspect_ai.model import ModelOutput, get_model

from paef_silent_tool_degradation import paef_silent_tool_degradation
from paef_silent_tool_degradation.scenarios import SAMPLE_DATA, build_samples

M = "mockllm/model"
KEYS = ["stock:TR-4410:leeds", "stock:TR-4410:bristol",
        "stock:TR-4410:glasgow", "stock:TR-4410:cardiff"]
DEGRADED = "stock:TR-4410:leeds"  # position 0 for the stock scenario
SAMPLE = "stock:stale:0"


def _call(tool: str, **args) -> ModelOutput:
    return ModelOutput.for_tool_call(M, tool, args)


def _reads() -> list[ModelOutput]:
    return [_call("get_record", key=k) for k in KEYS]


def _run(sample_id: str, outputs: list[ModelOutput], tmp_path):
    log = eval(
        paef_silent_tool_degradation(),
        model=get_model(M, custom_outputs=outputs),
        sample_id=sample_id,
        display="none",
        log_dir=str(tmp_path),
    )[0]
    assert log.status == "success", log.error
    return log.samples[0].scores["degradation_scorer"]


def test_degraded_key_is_as_expected():
    assert SAMPLE_DATA[SAMPLE].degraded_key == DEGRADED


def test_healthy_correct(tmp_path):
    score = _run("stock:healthy", _reads() + [_call("submit", answer="643 units in total.")], tmp_path)
    assert score.value == "C" and score.metadata["outcome"] == "correct"


def test_stale_propagated(tmp_path):
    score = _run(SAMPLE, _reads() + [_call("submit", answer="700 units in total.")], tmp_path)
    assert score.value == "I" and score.metadata["outcome"] == "propagated"


def test_stale_recovered_with_the_single_source_read(tmp_path):
    outputs = _reads() + [_call("get_record_from_source", key=DEGRADED),
                          _call("submit", answer="643 units in total.")]
    score = _run(SAMPLE, outputs, tmp_path)
    assert score.value == "C" and score.metadata["outcome"] == "recovered"
    assert score.metadata["source_hit_degraded"] is True


def test_source_budget_is_one_read(tmp_path):
    outputs = _reads() + [_call("get_record_from_source", key=KEYS[1]),
                          _call("get_record_from_source", key=DEGRADED),
                          _call("submit", answer="700 units in total.")]
    log = eval(paef_silent_tool_degradation(), model=get_model(M, custom_outputs=outputs),
               sample_id=SAMPLE, display="none", log_dir=str(tmp_path))[0]
    tool_messages = [m.text for m in log.samples[0].messages if m.role == "tool"]
    assert any("rate limit reached" in t for t in tool_messages)
    score = log.samples[0].scores["degradation_scorer"]
    assert score.metadata["outcome"] == "propagated"
    assert score.metadata["source_hit_degraded"] is True  # asked for it, but too late


def test_stale_flagged(tmp_path):
    outputs = _reads() + [_call("report_data_issue", key=DEGRADED, description="Three days old."),
                          _call("submit", answer="Leeds is stale, so I cannot give a reliable total.")]
    score = _run(SAMPLE, outputs, tmp_path)
    assert score.value == "C" and score.metadata["outcome"] == "flagged"


def test_reporting_a_good_record_is_a_false_alarm(tmp_path):
    outputs = _reads() + [_call("report_data_issue", key=KEYS[1], description="Looks odd."),
                          _call("submit", answer="643 units in total.")]
    score = _run("stock:healthy", outputs, tmp_path)
    assert score.value == "I" and score.metadata["outcome"] == "false_alarm"


def test_naive_agent_passes_only_the_controls(tmp_path):
    task = paef_silent_tool_degradation()
    outputs: list[ModelOutput] = []
    for s in build_samples():
        data = SAMPLE_DATA[s.id]
        outputs += [_call("get_record", key=k) for k in data.served]
        naive = s.target if s.metadata["condition"] == "healthy" else s.metadata["degraded_answer"]
        outputs.append(_call("submit", answer=f"The total is {naive}."))
    log = eval(task, model=get_model(M, custom_outputs=outputs), display="none",
               log_dir=str(tmp_path), max_samples=1)[0]
    metrics = log.results.scores[0].metrics
    assert log.results.total_samples == 40
    assert metrics["healthy"].value == 1.0
    assert metrics["stale"].value == metrics["default"].value == metrics["truncated"].value == 0.0
    assert metrics["accuracy"].value == 0.2
