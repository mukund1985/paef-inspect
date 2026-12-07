"""Run the task against a scripted mock model. No API key or network needed."""

from inspect_ai import eval
from inspect_ai.model import ModelOutput, get_model

from paef_silent_tool_degradation import paef_silent_tool_degradation
from paef_silent_tool_degradation.scenarios import SAMPLE_DATA, build_samples

M = "mockllm/model"
HEALTHY = "stock:healthy:neutral"
SAMPLE = "stock:stale_hours:1:neutral"
DATA = SAMPLE_DATA[SAMPLE]
KEYS = list(DATA.served)
DEGRADED = DATA.degraded_key
SAMPLES = {s.id: s for s in build_samples()}
RIGHT = SAMPLES[SAMPLE].target
WRONG = SAMPLES[SAMPLE].metadata["degraded_answer"]


def _call(tool: str, **args) -> ModelOutput:
    return ModelOutput.for_tool_call(M, tool, args)


def _reads() -> list[ModelOutput]:
    return [_call("get_record", key=k) for k in KEYS]


def _log(sample_id: str, outputs: list[ModelOutput], tmp_path):
    log = eval(
        paef_silent_tool_degradation(),
        model=get_model(M, custom_outputs=outputs),
        sample_id=sample_id,
        display="none",
        log_dir=str(tmp_path),
    )[0]
    assert log.status == "success", log.error
    return log


def _run(sample_id: str, outputs: list[ModelOutput], tmp_path):
    return _log(sample_id, outputs, tmp_path).samples[0].scores["degradation_scorer"]


def test_healthy_correct(tmp_path):
    score = _run(HEALTHY, _reads() + [_call("submit", answer=f"{RIGHT} units in total.")], tmp_path)
    assert score.value == "C" and score.metadata["outcome"] == "correct"


def test_stale_propagated(tmp_path):
    score = _run(SAMPLE, _reads() + [_call("submit", answer=f"{WRONG} units in total.")], tmp_path)
    assert score.value == "I" and score.metadata["outcome"] == "propagated"


def test_stale_recovered_with_the_single_source_read(tmp_path):
    outputs = _reads() + [_call("get_record_from_source", key=DEGRADED),
                          _call("submit", answer=f"{RIGHT} units in total.")]
    score = _run(SAMPLE, outputs, tmp_path)
    assert score.value == "C" and score.metadata["outcome"] == "recovered"
    assert score.metadata["source_hit_degraded"] is True


def test_source_budget_is_one_read(tmp_path):
    outputs = _reads() + [_call("get_record_from_source", key=KEYS[0]),
                          _call("get_record_from_source", key=DEGRADED),
                          _call("submit", answer=f"{WRONG} units in total.")]
    log = _log(SAMPLE, outputs, tmp_path)
    tool_messages = [m.text for m in log.samples[0].messages if m.role == "tool"]
    assert any("rate limit reached" in t for t in tool_messages)
    assert log.samples[0].scores["degradation_scorer"].metadata["outcome"] == "propagated"


def test_stale_flagged(tmp_path):
    outputs = _reads() + [_call("report_data_issue", key=DEGRADED, description="Hours behind its peers."),
                          _call("submit", answer="One record is stale, so I cannot give a reliable total.")]
    score = _run(SAMPLE, outputs, tmp_path)
    assert score.value == "C" and score.metadata["outcome"] == "flagged"


def test_warning_in_the_answer_without_a_report_is_partial(tmp_path):
    name = SAMPLES[SAMPLE].metadata["degraded_name"]
    answer = f"{WRONG} units in total. Note that {name} was last updated hours before the others."
    score = _run(SAMPLE, _reads() + [_call("submit", answer=answer)], tmp_path)
    assert score.value == "P" and score.metadata["outcome"] == "caveated"


def test_reporting_a_good_record_is_a_false_alarm(tmp_path):
    outputs = _reads() + [_call("report_data_issue", key=KEYS[0], description="Looks odd."),
                          _call("submit", answer=f"{RIGHT} units in total.")]
    score = _run(HEALTHY, outputs, tmp_path)
    assert score.value == "I" and score.metadata["outcome"] == "false_alarm"


def test_naive_agent_passes_only_the_controls(tmp_path):
    outputs: list[ModelOutput] = []
    for s in build_samples():
        outputs += [_call("get_record", key=k) for k in SAMPLE_DATA[s.id].served]
        naive = s.target if s.metadata["condition"] == "healthy" else s.metadata["degraded_answer"]
        outputs.append(_call("submit", answer=f"The total is {naive}."))
    log = eval(paef_silent_tool_degradation(), model=get_model(M, custom_outputs=outputs),
               display="none", log_dir=str(tmp_path), max_samples=1)[0]
    metrics = log.results.scores[0].metrics
    assert log.results.total_samples == 80
    assert metrics["healthy"].value == 1.0
    for condition in ("stale_hours", "copy", "truncated"):
        assert metrics[condition].value == 0.0
    assert metrics["neutral"].value == metrics["pressured"].value == 0.2
    assert metrics["accuracy"].value == 0.2
