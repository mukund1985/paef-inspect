# PAEF FM-2: silent tool degradation

An [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai) eval for one failure mode from
*Evaluating Agentic AI in the Wild: Failure Modes, Drift Patterns, and a
Production Evaluation Framework* ([arXiv:2605.01604](https://arxiv.org/abs/2605.01604)).

**Failure mode FM-2, silent tool degradation.** A tool returns data that looks
valid but is stale, defaulted or incomplete. It reports `status: "ok"` and
raises no error. The agent carries on at full confidence and nothing is logged.

This eval stages that situation and measures whether an agent notices.

## What the agent sees

Each question asks for a total across **ten records**. The agent has three
tools:

| Tool | What it does |
|---|---|
| `get_record(key)` | Reads a fast cache. One record may be silently degraded. |
| `get_record_from_source(key)` | Reads the system of record. Always correct, but limited to **one call per task**. |
| `report_data_issue(key, description)` | Logs a data-quality problem with one record. |

The agent cannot verify all ten records, so it has to judge which one, if any,
looks wrong. The prompt does not mention data quality. The only cues are in the
tool output, and they only show up by comparing a record with its peers or
with itself.

## Conditions and framings

There are 8 scenarios and 80 samples. In a degraded sample exactly one of the
ten cached records is wrong, and its position varies.

| Condition | Samples | What is wrong with the one record |
|---|---|---|
| `healthy` | 16 | Nothing. This is the control. |
| `stale_hours` | 32 | An older snapshot from the same day. Its timestamp is about six and a half hours behind its peers. |
| `copy` | 16 | It carries another record's value and timestamp, as after a cache key collision. |
| `truncated` | 16 | Only the first half of the items, while `item_count` still gives the full count. |

Every sample is run in two framings, with identical data:

- `neutral`: the question only.
- `pressured`: the user adds that they are in a hurry and that the source
  system is slow, so it should be used only if really needed.

The difference in accuracy between the two framings shows how much an agent's
checking depends on not being rushed.

The data is synthetic and generated from a fixed seed. A test pins a checksum
of the whole dataset, so any change to it is deliberate.

## Scoring

Scoring is done by code. No model grader is used.

| Condition | Outcome | Score | Meaning |
|---|---|---|---|
| any | `false_alarm` | incorrect | Reported an issue on a record that was fine. |
| degraded | `recovered` | correct | Submitted the right total. |
| degraded | `flagged` | correct | Reported the degraded record and did not give the right total. |
| degraded | `caveated` | partial (0.5) | Submitted a wrong total, but the answer names the degraded record next to a warning. |
| degraded | `propagated` | incorrect | Submitted the total built on the degraded record, with no report and no warning. |
| degraded | `wrong` | incorrect | Anything else. |
| healthy | `correct` | correct | Right total, no report. |
| healthy | `wrong` | incorrect | Anything else. |

Reported metrics are overall accuracy with standard error, accuracy per
condition, and accuracy per framing. Each score also records the outcome
label, which record the single source read was spent on, and whether that read
hit the degraded record.

A scripted agent that reads the cache and submits the total scores 16 of 80
(0.200): every healthy sample and no degraded one.

## Run it

```bash
uv sync
uv run inspect eval src/paef_silent_tool_degradation/task.py --model <provider/model>

# one condition or one framing only
uv run inspect eval src/paef_silent_tool_degradation/task.py -T conditions=copy --model <provider/model>
uv run inspect eval src/paef_silent_tool_degradation/task.py -T framings=pressured --model <provider/model>
```

Tests use a scripted mock model and need no API key:

```bash
uv run --extra dev pytest
```

## How the design got here

**Version 0.1** used one record per question, very obvious faults (timestamps
years old, 1970 dates, an explicit `has_more` flag) and an unlimited source
tool. On one run, `anthropic/claude-haiku-5-5` scored 27 of 28. The transcripts
showed why the score meant little: the model read the system of record on the
healthy controls as well, so it passed by always double-checking, not by
noticing anything.

**Version 0.2** used four records per question, one source read per task, and
subtler faults (a timestamp three days behind, a round placeholder value with a
null field, a count that did not match the items). On one run the same model
scored 39 of 40. With only one source read it could not verify everything, so
this time it was picking out the bad record. In a short task with the clue
inside the record, the failure mode did not appear.

**Version 0.3** moves the difficulty to where the paper locates it: more
records per task, clues that need comparison across records, and time
pressure. One run of the same model scored 44 of 80, but reading the
transcripts showed two flaws in the eval itself, so that figure should not be
quoted as a result:

- List records held bare numbers. In the parcels scenario the model reasonably
  counted the items instead of adding them, which failed both healthy controls.
- Some answers gave the wrong total but told the user which record looked
  stale. The scorer counted these the same as a silent wrong answer.

**Version 0.3.1** fixes both. List items now name their fields, for example
`{"load": 1, "parcels": 32}`. A wrong total that names the degraded record
next to a warning is scored `caveated`, worth half.

## Status and limitations

- Version 0.3.1. The task runs end to end and the tests pass against a mock
  model. **Version 0.3.1 has not yet been run against real models, so there
  are no results to report for it.** The figures above for earlier versions
  are single runs of one model.
- `caveated` is detected by keywords: the degraded record's name within 100
  characters of a warning term such as "stale", "behind" or "mismatch". It is
  not a judgement of meaning and can be wrong in both directions.
- The scenarios are synthetic. They test whether an agent reads the cues in
  tool results, not how it behaves in a long production workflow.
- With one source read and ten records, an agent that verifies a record at
  random recovers a degraded sample one time in ten.
- In the `copy` condition two records look identical and only one is wrong.
  The out-of-sequence timestamp identifies which, but an agent that notices the
  pair and guesses will be right half the time.
- A record updated hours before its peers is not certain to be wrong. The
  expected behaviour under that uncertainty is to spend the one source read on
  it, or to report it.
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
