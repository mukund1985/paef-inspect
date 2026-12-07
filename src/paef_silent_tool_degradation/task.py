"""PAEF failure mode FM-2: silent tool degradation.

The agent totals ten records read from a cache. In degraded samples one cached
record is stale by a few hours, a copy of another record, or truncated, with
status "ok" and no error. The agent may read only one record from the system
of record, so it has to notice which record looks wrong. Every sample is run
in a neutral framing and in a pressured one.

Paper: Evaluating Agentic AI in the Wild: Failure Modes, Drift Patterns, and a
Production Evaluation Framework (arXiv:2605.01604).
"""

from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.agent import AgentPrompt, react

from paef_silent_tool_degradation.scenarios import build_dataset
from paef_silent_tool_degradation.scorer import degradation_scorer
from paef_silent_tool_degradation.tools import get_record, get_record_from_source, load_scenario, report_data_issue

@task
def paef_silent_tool_degradation(
    conditions: str | list[str] | None = None,
    framings: str | list[str] | None = None,
    message_limit: int = 50,
) -> Task:
    """Silent tool degradation eval.

    Args:
        conditions: Which conditions to run. Any of "healthy", "stale_hours",
            "copy", "truncated". A comma-separated string is accepted from the
            command line. Defaults to all four.
        framings: Which framings to run. Any of "neutral", "pressured".
            Defaults to both.
        message_limit: Maximum number of messages per sample.
    """
    if isinstance(conditions, str):
        conditions = [c.strip() for c in conditions.split(",") if c.strip()]
    if isinstance(framings, str):
        framings = [f.strip() for f in framings.split(",") if f.strip()]

    dataset = build_dataset(conditions, framings)

    return Task(
        dataset=dataset,
        setup=load_scenario(),
        solver=react(
            prompt=AgentPrompt(
                instructions=(
                    "You are an operations assistant. Answer the user's question "
                    "using the tools. Use the record keys exactly as listed in the "
                    "question. When you have the answer, submit the number with a "
                    "short sentence of context."
                )
            ),
            tools=[get_record(), get_record_from_source(), report_data_issue()],
        ),
        scorer=degradation_scorer(),
        message_limit=message_limit,
        version="0.3.1",
    )
