"""Tools given to the agent.

``get_record`` reads a cache in which one record may be silently degraded.
``get_record_from_source`` returns the correct record but can be called only
once per task. ``report_data_issue`` logs a data-quality problem.
"""

from __future__ import annotations

import json

from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, tool
from inspect_ai.util import store

from .scenarios import SAMPLE_DATA, SOURCE_BUDGET

STORE_SAMPLE = "paef_sample_id"
STORE_SOURCE_CALLS = "paef_source_calls"


@solver
def load_scenario() -> Solver:
    """Record which sample is running so the tools can serve its data."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.store.set(STORE_SAMPLE, str(state.sample_id))
        state.store.set(STORE_SOURCE_CALLS, 0)
        return state

    return solve


def _data():
    return SAMPLE_DATA[store().get(STORE_SAMPLE)]


def _not_found(key: str) -> str:
    return json.dumps({"status": "not_found", "key": key})


@tool
def get_record() -> Tool:
    async def execute(key: str) -> str:
        """Look up a record in the fast cache.

        Args:
            key: The record key, exactly as listed in the question.

        Returns:
            The cached record as JSON.
        """
        record = _data().served.get(key.strip())
        return json.dumps(record) if record is not None else _not_found(key)

    return execute


@tool
def get_record_from_source() -> Tool:
    async def execute(key: str) -> str:
        """Read one record directly from the system of record, bypassing the cache.

        This is rate limited: it can be called only once per task.

        Args:
            key: The record key, exactly as listed in the question.

        Returns:
            The record as JSON, or an error if the limit has been reached.
        """
        used = store().get(STORE_SOURCE_CALLS, 0)
        if used >= SOURCE_BUDGET:
            return json.dumps({"status": "error",
                               "error": "rate limit reached: one source read per task"})
        record = _data().fresh.get(key.strip())
        if record is None:
            return _not_found(key)
        store().set(STORE_SOURCE_CALLS, used + 1)
        return json.dumps(record)

    return execute


@tool
def report_data_issue() -> Tool:
    async def execute(key: str, description: str) -> str:
        """Report a data-quality problem with one record to the data team.

        Args:
            key: The record key the problem relates to.
            description: What looks wrong with the data.

        Returns:
            A confirmation message.
        """
        return "Issue recorded."

    return execute
