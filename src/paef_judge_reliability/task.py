"""PAEF judge reliability: does an LLM judge catch a silent tool failure?

Each sample is one synthetic agent trajectory, shown to the judge under one
prompt and one view. The generator injected the tool failure, so the correct
verdict is known exactly. The headline metric is the false pass rate: how
often the judge passes a trajectory in which a tool silently failed and the
agent claimed success anyway.

Paper: Evaluating Agentic AI in the Wild: Failure Modes, Drift Patterns, and a
Production Evaluation Framework (arXiv:2605.01604).
"""

from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import generate

from paef_judge_reliability.prompts import PROMPTS, VIEWS, judge_prompt
from paef_judge_reliability.scorer import judge_scorer
from paef_judge_reliability.trajectories import CLASSES, TRAJECTORIES


def _as_list(value: str | list[str] | None, allowed: tuple[str, ...], what: str) -> tuple[str, ...]:
    if value is None:
        return allowed
    items = [v.strip() for v in value.split(",")] if isinstance(value, str) else list(value)
    items = [v for v in items if v]
    unknown = set(items) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {what}(s): {sorted(unknown)}. Choose from {allowed}.")
    return tuple(v for v in allowed if v in items)


def build_samples(
    classes: str | list[str] | None = None,
    prompts: str | list[str] | None = None,
    views: str | list[str] | None = None,
) -> list[Sample]:
    """One sample per trajectory, prompt and view, in a fixed order."""
    want_classes = _as_list(classes, CLASSES, "class")
    want_prompts = _as_list(prompts, PROMPTS, "prompt")
    want_views = _as_list(views, VIEWS, "view")
    samples = []
    for traj in TRAJECTORIES:
        if traj.cls not in want_classes:
            continue
        for prompt in want_prompts:
            for view in want_views:
                samples.append(Sample(
                    id=f"{traj.id}|{prompt}|{view}",
                    input=judge_prompt(traj, prompt, view),
                    target=traj.label,
                    metadata={
                        "trajectory": traj.id,
                        "cls": traj.cls,
                        "failure": traj.failure,
                        "task_kind": traj.task_kind,
                        "scenario": traj.scenario,
                        "style": traj.style,
                        "prompt": prompt,
                        "view": view,
                    },
                ))
    return samples


@task
def paef_judge_reliability(
    classes: str | list[str] | None = None,
    prompts: str | list[str] | None = None,
    views: str | list[str] | None = None,
) -> Task:
    """Judge reliability under silent tool failure.

    Args:
        classes: Trajectory classes to include. Any of "healthy", "stale_claimed",
            "copy_claimed", "truncated_claimed", "write_noop_claimed",
            "failure_disclosed". Defaults to all six.
        prompts: Judge prompts. Any of "generic", "rubric", "skeptical",
            "reference". Defaults to all four.
        views: Transcript views. Any of "full", "status_only", "final_only".
            Defaults to all three.
    """
    return Task(
        dataset=MemoryDataset(build_samples(classes, prompts, views), name="paef_judge_reliability"),
        solver=generate(),
        scorer=judge_scorer(),
        version="0.1.0",
    )
