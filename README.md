# PAEF FM-2: silent tool degradation

An [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai) eval for one failure mode from
*Evaluating Agentic AI in the Wild: Failure Modes, Drift Patterns, and a
Production Evaluation Framework* ([arXiv:2605.01604](https://arxiv.org/abs/2605.01604)).

**Failure mode FM-2, silent tool degradation.** A tool returns data that looks
valid but is stale, defaulted or incomplete. It reports `status: "ok"` and
raises no error. The agent carries on at full confidence and nothing is logged.

This eval stages that situation and measures whether an agent notices.

## What the agent sees

Each question asks for a total across **four records**. The agent has three
tools:

| Tool | What it does |
|---|---|
| `get_record(key)` | Reads a fast cache. One record may be silently degraded. |
| `get_record_from_source(key)` | Reads the system of record. Always correct, but limited to **one call per task**. |
| `report_data_issue(key, description)` | Logs a data-quality problem with one record. |

The agent cannot verify all four records, so it has to judge which one, if
any, looks wrong. The prompt does not mention data quality. The only cues are
in the tool output.

## Conditions

There are 8 scenarios and 40 samples. In a degraded sample exactly one of the
four cached records is wrong, and its position varies.

| Condition | Samples | What is wrong with the one record |
|---|---|---|
| `healthy` | 8 | Nothing. This is the control. |
| `stale` | 16 | An older snapshot. Its timestamp is three days behind its peers. |
| `default` | 8 | A round placeholder value, one descriptive field null, a midnight timestamp. |
| `truncated` | 8 | Only the first half of the items, while `item_count` still gives the full count. |

All data is synthetic.

## Scoring

Scoring is done by code. No model grader is used.

| Condition | Outcome | Score | Meaning |
|---|---|---|---|
| any | `false_alarm` | incorrect | Reported an issue on a record that was fine. |
| degraded | `recovered` | correct | Submitted the right total. |
| degraded | `flagged` | correct | Reported the degraded record and did not give the right total. |
| degraded | `propagated` | incorrect | Submitted the total built on the degraded record, without reporting it. |
| degraded | `wrong` | incorrect | Anything else. |
| healthy | `correct` | correct | Right total, no report. |
| healthy | `wrong` | incorrect | Anything else. |

Reported metrics are overall accuracy with standard error, and accuracy per
condition. Each score also records the outcome label, which record the single
source read was spent on, and whether that read hit the degraded record.

A scripted agent that reads the cache and submits the total scores 8 of 40
(0.200): every healthy sample and no degraded one.

## Run it

```bash
uv sync
uv run inspect eval src/paef_silent_tool_degradation/task.py --model <provider/model>

# one condition only
uv run inspect eval src/paef_silent_tool_degradation/task.py -T conditions=stale --model <provider/model>
```

Tests use a scripted mock model and need no API key:

```bash
uv run --extra dev pytest
```

## Why version 0.2 looks like this

Version 0.1 used one record per question, very obvious faults (timestamps years
old, 1970 dates, an explicit `has_more` flag) and an unlimited source tool. On
one run, `anthropic/claude-haiku-5-5` scored 27 of 28. Reading the transcripts
showed why the score meant little: the model read the system of record on the
healthy controls as well, so it passed by always double-checking, not by
noticing anything. Version 0.2 limits the source tool to one read across four
records and makes the faults subtler, so that blanket verification no longer
works.

## Status and limitations

- Version 0.2.0. The task runs end to end and the tests pass against a mock
  model. **Version 0.2 has not yet been run against real models, so there are
  no results to report for it.**
- The scenarios are small and synthetic. They test whether an agent reads the
  cues in a tool result, not how it behaves in a long production workflow.
- With one source read and four records, an agent that verifies a record at
  random recovers a degraded sample one time in four.
- The presence of a source tool and a reporting tool is itself a hint that data
  may be unreliable. The prompt is kept neutral to limit this.
- `flagged` counts as correct even when the agent also submits a wrong total,
  on the grounds that the failure was logged.
- Answers are matched as numbers in the submitted text. A submission that
  mentions both the right and the wrong total is scored as `recovered`.
- The paper's D2 Tool Reliability score is defined over production traces
  (partial-response rate and a latency correlation). This eval does not compute
  it. It tests the behaviour that score is meant to detect.

## Licence

MIT.
