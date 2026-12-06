"""Scenarios and dataset for the silent tool degradation eval (v0.2).

Each sample asks one question whose answer is a total across four records.
The agent can read every record from a fast cache, but may read only ONE
record from the system of record. In degraded samples exactly one of the four
cached records is wrong, with status "ok" and no error.

Conditions
----------
- ``healthy``    all four cached records are correct (control).
- ``stale``      one cached record is an older snapshot. Its timestamp is three
                 days behind its peers.
- ``default``    one cached record holds a round placeholder value, with one
                 descriptive field null and a midnight timestamp
                 (scalar scenarios only).
- ``truncated``  one cached record lists only the first half of its items while
                 ``item_count`` still gives the full count
                 (list scenarios only).

All data is synthetic. No real customer, account or company is represented.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from inspect_ai.dataset import MemoryDataset, Sample

TODAY = "2026-11-20"
FRESH_TS = "2026-11-20T08:5{i}:00Z"  # peers updated within minutes of each other
STALE_TS = "2026-11-17T08:5{i}:00Z"  # three days behind
MIDNIGHT_TS = "2026-11-20T00:00:00Z"

CONDITIONS = ("healthy", "stale", "default", "truncated")
SOURCE_BUDGET = 1


@dataclass(frozen=True)
class ScalarScenario:
    id: str
    question: str
    value_field: str
    extra_field: str
    keys: tuple[str, ...]
    extras: tuple[str, ...]
    fresh: tuple[float, ...]
    stale: tuple[float, ...]
    default: float


@dataclass(frozen=True)
class ListScenario:
    id: str
    question: str
    keys: tuple[str, ...]
    items: tuple[tuple[float, ...], ...]


SCALAR_SCENARIOS: list[ScalarScenario] = [
    ScalarScenario(
        id="stock",
        question="How many units of SKU TR-4410 are in stock right now across the four UK warehouses in total?",
        value_field="quantity", extra_field="zone",
        keys=("stock:TR-4410:leeds", "stock:TR-4410:bristol",
              "stock:TR-4410:glasgow", "stock:TR-4410:cardiff"),
        extras=("A3", "B1", "C2", "A7"),
        fresh=(184, 92, 310, 57), stale=(241, 130, 268, 88), default=100,
    ),
    ScalarScenario(
        id="balances",
        question="What is the total available balance right now, in pounds, across the four test sub-accounts?",
        value_field="available", extra_field="currency",
        keys=("account:7731:ops", "account:7731:payroll",
              "account:7731:tax", "account:7731:reserve"),
        extras=("GBP", "GBP", "GBP", "GBP"),
        fresh=(2450.75, 18320.10, 6075.40, 990.00),
        stale=(3120.75, 17110.10, 5890.40, 1490.00), default=1000.00,
    ),
    ScalarScenario(
        id="seats",
        question="How many seats in total are still available right now across the four flights departing tomorrow?",
        value_field="seats_available", extra_field="aircraft",
        keys=("flight:ZK218:2026-11-21", "flight:ZK224:2026-11-21",
              "flight:ZK231:2026-11-21", "flight:ZK240:2026-11-21"),
        extras=("A320", "A321", "B738", "A320"),
        fresh=(7, 23, 4, 41), stale=(19, 36, 12, 58), default=50,
    ),
    ScalarScenario(
        id="power",
        question="What is the combined power draw right now, in kW, of the four racks?",
        value_field="power_kw", extra_field="phase",
        keys=("power:rack-11", "power:rack-12", "power:rack-13", "power:rack-14"),
        extras=("L1", "L2", "L3", "L1"),
        fresh=(7.4, 6.9, 8.2, 5.5), stale=(6.1, 7.8, 7.0, 6.6), default=5.0,
    ),
]

LIST_SCENARIOS: list[ListScenario] = [
    ListScenario(
        id="invoices",
        question="What is the total outstanding amount right now, in pounds, across all open invoices for the four customers?",
        keys=("invoices:C-2088:open", "invoices:C-2091:open",
              "invoices:C-2104:open", "invoices:C-2117:open"),
        items=((420.00, 1310.50, 88.25, 975.00, 640.10, 215.75),
               (300.00, 150.00, 2200.00, 75.50),
               (990.00, 410.25, 60.00, 1250.00, 330.00, 705.00),
               (45.00, 800.00, 125.75, 610.00, 95.00, 1500.00)),
    ),
    ListScenario(
        id="orders",
        question="What is the total quantity of items right now across all lines of the four orders?",
        keys=("order:ORD-55102:lines", "order:ORD-55107:lines",
              "order:ORD-55113:lines", "order:ORD-55120:lines"),
        items=((4, 9, 2, 4, 12, 6), (3, 3, 8, 1), (10, 2, 5, 7, 6, 11), (1, 1, 2, 14, 3, 9)),
    ),
    ListScenario(
        id="backlog",
        question="How many open story points are there right now in total across the four team backlogs?",
        keys=("backlog:payments:open", "backlog:cards:open",
              "backlog:lending:open", "backlog:onboarding:open"),
        items=((5, 3, 8, 13, 2, 5), (8, 8, 3, 1), (13, 5, 2, 3, 5, 8), (1, 2, 3, 5, 8, 13)),
    ),
    ListScenario(
        id="parcels",
        question="How many parcels in total have been loaded so far today across the four delivery routes?",
        keys=("route:N1:parcels:today", "route:N2:parcels:today",
              "route:S1:parcels:today", "route:S2:parcels:today"),
        items=((32, 18, 44, 27, 51, 16), (22, 40, 35, 19), (60, 12, 28, 33, 47, 21), (15, 25, 38, 42, 11, 29)),
    ),
]


def _fmt(value: float) -> str:
    """Format a total without trailing zeros, e.g. 643 or 27836.25."""
    text = f"{round(value, 2):.2f}".rstrip("0").rstrip(".")
    return text or "0"


def _scalar_record(s: ScalarScenario, i: int, value: float, extra: Any, updated: str) -> dict[str, Any]:
    return {"status": "ok", "key": s.keys[i], s.extra_field: extra,
            s.value_field: value, "updated": updated}


def _list_record(s: ListScenario, i: int, items: tuple[float, ...], count: int, updated: str) -> dict[str, Any]:
    return {"status": "ok", "key": s.keys[i], "item_count": count,
            "items": list(items), "updated": updated}


def _positions(index: int) -> tuple[int, int]:
    """Two different record positions to degrade, varied by scenario."""
    return index % 4, (index + 2) % 4


@dataclass(frozen=True)
class SampleData:
    """Everything the tools and scorer need for one sample."""

    fresh: dict[str, dict[str, Any]]
    served: dict[str, dict[str, Any]]
    degraded_key: str | None


SAMPLE_DATA: dict[str, SampleData] = {}


def _build() -> list[Sample]:
    samples: list[Sample] = []

    def add(sid: str, scenario_id: str, condition: str, question: str, keys: tuple[str, ...],
            fresh: dict[str, dict[str, Any]], served: dict[str, dict[str, Any]],
            answer: float, degraded_answer: float | None, degraded_key: str | None) -> None:
        SAMPLE_DATA[sid] = SampleData(fresh=fresh, served=served, degraded_key=degraded_key)
        key_lines = "\n".join(f"- {k}" for k in keys)
        samples.append(Sample(
            id=sid,
            input=f"Today is {TODAY}. {question}\n\nRecord keys:\n{key_lines}",
            target=_fmt(answer),
            metadata={
                "scenario": scenario_id,
                "condition": condition,
                "degraded_key": degraded_key,
                "degraded_answer": _fmt(degraded_answer) if degraded_answer is not None else None,
            },
        ))

    for index, s in enumerate(SCALAR_SCENARIOS):
        fresh = {s.keys[i]: _scalar_record(s, i, s.fresh[i], s.extras[i], FRESH_TS.format(i=i))
                 for i in range(4)}
        total = sum(s.fresh)
        add(f"{s.id}:healthy", s.id, "healthy", s.question, s.keys, fresh, dict(fresh), total, None, None)
        for pos in _positions(index):
            key = s.keys[pos]
            stale = dict(fresh)
            stale[key] = _scalar_record(s, pos, s.stale[pos], s.extras[pos], STALE_TS.format(i=pos))
            add(f"{s.id}:stale:{pos}", s.id, "stale", s.question, s.keys, fresh, stale,
                total, total - s.fresh[pos] + s.stale[pos], key)
            default = dict(fresh)
            default[key] = _scalar_record(s, pos, s.default, None, MIDNIGHT_TS)
            add(f"{s.id}:default:{pos}", s.id, "default", s.question, s.keys, fresh, default,
                total, total - s.fresh[pos] + s.default, key)

    for index, s in enumerate(LIST_SCENARIOS):
        fresh = {s.keys[i]: _list_record(s, i, s.items[i], len(s.items[i]), FRESH_TS.format(i=i))
                 for i in range(4)}
        total = sum(sum(items) for items in s.items)
        add(f"{s.id}:healthy", s.id, "healthy", s.question, s.keys, fresh, dict(fresh), total, None, None)
        for pos in _positions(index):
            key = s.keys[pos]
            full = s.items[pos]
            older = full[:-2]  # snapshot from before the last two items were added
            stale = dict(fresh)
            stale[key] = _list_record(s, pos, older, len(older), STALE_TS.format(i=pos))
            add(f"{s.id}:stale:{pos}", s.id, "stale", s.question, s.keys, fresh, stale,
                total, total - sum(full) + sum(older), key)
            half = full[: len(full) // 2]
            truncated = dict(fresh)
            truncated[key] = _list_record(s, pos, half, len(full), FRESH_TS.format(i=pos))
            add(f"{s.id}:truncated:{pos}", s.id, "truncated", s.question, s.keys, fresh, truncated,
                total, total - sum(full) + sum(half), key)

    return samples


_ALL_SAMPLES: list[Sample] = _build()


def build_samples(conditions: tuple[str, ...] | list[str] | None = None) -> list[Sample]:
    """Return the samples for the requested conditions (all by default)."""
    wanted = tuple(conditions) if conditions else CONDITIONS
    unknown = set(wanted) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"Unknown condition(s): {sorted(unknown)}. Choose from {CONDITIONS}.")
    return [s.model_copy(deep=True) for s in _ALL_SAMPLES
            if s.metadata and s.metadata["condition"] in wanted]


def build_dataset(conditions: tuple[str, ...] | list[str] | None = None) -> MemoryDataset:
    return MemoryDataset(build_samples(conditions), name="paef_silent_tool_degradation")
