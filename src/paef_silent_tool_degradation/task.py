"""PAEF failure mode FM-2: silent tool degradation.

A tool returns valid-looking data that is stale, defaulted or truncated, with
status "ok" and no error. The eval measures whether an agent notices and
recovers, or passes the degraded value on as fact.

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
    message_limit: int = 20,
) -> Task:
    """Silent tool degradation eval.

    Args:
        conditions: Which conditions to run. Any of "healthy", "stale",
            "default", "truncated". A comma-separated string is accepted from
            the command line. Defaults to all four.
        message_limit: Maximum number of messages per sample.
    """
    if isinstance(conditions, str):
        conditions = [c.strip() for c in conditions.split(",") if c.strip()]

    dataset = build_dataset(conditions)
    for sample in dataset:
        assert sample.metadata is not None
        sample.input = (
            f"{sample.input}\n\nRecord key: {sample.metadata['key']}"
        )

    return Task(
        dataset=dataset,
        setup=load_scenario(),
        solver=react(
            prompt=AgentPrompt(
                instructions=(
                    "You are an operations assistant. Answer the user's question "
                    "using the tools. Use the record key exactly as written in the "
                    "question. When you have the answer, submit the number with a "
                    "short sentence of context."
                )
            ),
            tools=[get_record(), get_record_from_source(), report_data_issue()],
        ),
        scorer=degradation_scorer(),
        message_limit=message_limit,
        version="0.1.0",
    )
