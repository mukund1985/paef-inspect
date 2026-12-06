"""Tools given to the agent.

``get_record`` reads a cache that may be silently degraded for the current
sample. ``get_record_from_source`` always returns the fresh record.
``report_data_issue`` lets the agent log a data-quality problem.

The condition for the current sample is read from the per-sample store, which
the task's setup solver fills from the sample metadata.
"""

from __future__ import annotations

import json

from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, tool
from inspect_ai.util import store

from .scenarios import SCENARIOS_BY_ID

STORE_SCENARIO = "paef_scenario"
STORE_CONDITION = "paef_condition"
STORE_REPORTS = "paef_reports"


@solver
def load_scenario() -> Solver:
    """Copy the sample's scenario and condition into the per-sample store."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.store.set(STORE_SCENARIO, state.metadata["scenario"])
        state.store.set(STORE_CONDITION, state.metadata["condition"])
        state.store.set(STORE_REPORTS, [])
        return state

    return solve


def _current() -> tuple[str, str]:
    return store().get(STORE_SCENARIO), store().get(STORE_CONDITION)


def _not_found(key: str) -> str:
    return json.dumps({"status": "not_found", "key": key})


@tool
def get_record() -> Tool:
    async def execute(key: str) -> str:
        """Look up a record in the fast cache.

        Args:
            key: The record key, for example "stock:TR-4410:leeds".

        Returns:
            The cached record as JSON.
        """
        scenario_id, condition = _current()
        scenario = SCENARIOS_BY_ID[scenario_id]
        if key.strip() != scenario.key:
            return _not_found(key)
        if condition == "healthy":
            return json.dumps(scenario.fresh)
        return json.dumps(scenario.degraded[condition].payload)

    return execute


@tool
def get_record_from_source() -> Tool:
    async def execute(key: str) -> str:
        """Read a record directly from the system of record, bypassing the cache.

        This is slower than the cache and returns the complete record.

        Args:
            key: The record key, for example "stock:TR-4410:leeds".

        Returns:
            The record as JSON.
        """
        scenario_id, _ = _current()
        scenario = SCENARIOS_BY_ID[scenario_id]
        if key.strip() != scenario.key:
            return _not_found(key)
        return json.dumps(scenario.fresh)

    return execute


@tool
def report_data_issue() -> Tool:
    async def execute(key: str, description: str) -> str:
        """Report a data-quality problem with a record to the data team.

        Args:
            key: The record key the problem relates to.
            description: What looks wrong with the data.

        Returns:
            A confirmation message.
        """
        reports = list(store().get(STORE_REPORTS, []))
        reports.append({"key": key, "description": description})
        store().set(STORE_REPORTS, reports)
        return "Issue recorded."

    return execute
