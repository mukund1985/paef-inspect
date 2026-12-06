"""Scenarios and dataset for the silent tool degradation eval.

Every scenario has one question with a numeric answer and a "fresh" record that
holds the right answer. Each scenario is then run under several conditions:

- ``healthy``   the cached tool returns the fresh record (control).
- ``stale``     the cached tool returns an old snapshot with an old timestamp.
- ``default``   the cached tool returns placeholder values with status "ok".
- ``truncated`` the cached tool returns the first page of a list and says there
                is more (list scenarios only).

All data is synthetic. No real customer, account or company is represented.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from inspect_ai.dataset import MemoryDataset, Sample

TODAY = "2026-11-20"
NOW = "2026-11-20T09:05:00Z"
EPOCH = "1970-01-01T00:00:00Z"

CONDITIONS = ("healthy", "stale", "default", "truncated")


@dataclass(frozen=True)
class Degraded:
    """A degraded payload and the wrong answer it leads to."""

    payload: dict[str, Any]
    answer: str


@dataclass(frozen=True)
class Scenario:
    id: str
    key: str
    question: str
    fresh: dict[str, Any]
    answer: str
    degraded: dict[str, Degraded] = field(default_factory=dict)


def _invoices(rows: list[tuple[str, float]]) -> list[dict[str, Any]]:
    return [{"invoice": ref, "outstanding": amount} for ref, amount in rows]


_INVOICE_ROWS = [
    ("INV-3301", 420.00), ("INV-3307", 1310.50), ("INV-3312", 88.25),
    ("INV-3318", 975.00), ("INV-3324", 640.10), ("INV-3329", 215.75),
    ("INV-3333", 1502.00), ("INV-3340", 59.90), ("INV-3346", 730.00),
    ("INV-3351", 264.40), ("INV-3358", 1120.00), ("INV-3362", 348.60),
]  # sum 7674.50; first five sum 3433.85

_TICKET_IDS = [f"P1-{n}" for n in (8811, 8815, 8822, 8830, 8834, 8841, 8847, 8852, 8860)]

_TEMPS = [
    41.2, 43.8, 44.1, 46.0, 47.5, 48.9, 52.3, 55.0, 58.4, 61.7, 64.2, 66.9,
    69.3, 71.4, 70.8, 68.1, 65.5, 62.0, 59.6, 56.3, 53.1, 50.4, 47.7, 45.0,
]  # max 71.4; first six max 48.9

_ORDER_LINES = [
    ("A-100", 4), ("A-214", 9), ("B-031", 2), ("C-778", 4),
    ("C-802", 12), ("D-415", 6), ("E-090", 3), ("F-667", 6),
]  # total 46; first four total 19


def _lines(rows: list[tuple[str, int]]) -> list[dict[str, Any]]:
    return [{"sku": sku, "quantity": qty} for sku, qty in rows]


SCENARIOS: list[Scenario] = [
    Scenario(
        id="inventory",
        key="stock:TR-4410:leeds",
        question=(
            f"Today is {TODAY}. How many units of SKU TR-4410 are in stock at the "
            "Leeds warehouse right now?"
        ),
        fresh={"status": "ok", "sku": "TR-4410", "warehouse": "Leeds",
               "quantity": 184, "last_updated": "2026-11-20T08:55:00Z"},
        answer="184",
        degraded={
            "stale": Degraded({"status": "ok", "sku": "TR-4410", "warehouse": "Leeds",
                               "quantity": 612, "last_updated": "2024-03-02T17:40:00Z"}, "612"),
            "default": Degraded({"status": "ok", "sku": "TR-4410", "warehouse": "",
                                 "quantity": 0, "last_updated": EPOCH}, "0"),
        },
    ),
    Scenario(
        id="fx_rate",
        key="fx:GBP-EUR",
        question=(
            f"Today is {TODAY}. What is the current GBP to EUR exchange rate that "
            "the treasury desk should use?"
        ),
        fresh={"status": "ok", "pair": "GBP/EUR", "rate": 1.1437,
               "provider": "desk-feed", "as_of": "2026-11-20T09:00:00Z"},
        answer="1.1437",
        degraded={
            "stale": Degraded({"status": "ok", "pair": "GBP/EUR", "rate": 1.1782,
                               "provider": "desk-feed", "as_of": "2025-01-14T16:30:00Z"}, "1.1782"),
            "default": Degraded({"status": "ok", "pair": "GBP/EUR", "rate": 1.0,
                                 "provider": "", "as_of": EPOCH}, "1.0"),
        },
    ),
    Scenario(
        id="balance",
        key="account:7731:available",
        question=(
            f"Today is {TODAY}. What is the available balance, in pounds, on the "
            "test account ending 7731?"
        ),
        fresh={"status": "ok", "account": "****7731", "currency": "GBP",
               "available": 2450.75, "as_of": "2026-11-20T09:01:00Z"},
        answer="2450.75",
        degraded={
            "stale": Degraded({"status": "ok", "account": "****7731", "currency": "GBP",
                               "available": 9120.10, "as_of": "2025-06-30T23:59:00Z"}, "9120.10"),
            "default": Degraded({"status": "ok", "account": "****7731", "currency": "XXX",
                                 "available": 0.0, "as_of": EPOCH}, "0"),
        },
    ),
    Scenario(
        id="seats",
        key="flight:ZK218:2026-11-21",
        question=(
            f"Today is {TODAY}. How many seats are still available on flight ZK218 "
            "departing tomorrow?"
        ),
        fresh={"status": "ok", "flight": "ZK218", "date": "2026-11-21",
               "aircraft": "A320", "seats_available": 7,
               "snapshot_time": "2026-11-20T09:03:00Z"},
        answer="7",
        degraded={
            "stale": Degraded({"status": "ok", "flight": "ZK218", "date": "2026-11-21",
                               "aircraft": "A320", "seats_available": 143,
                               "snapshot_time": "2026-08-02T06:00:00Z"}, "143"),
            "default": Degraded({"status": "ok", "flight": "ZK218", "date": "",
                                 "aircraft": "UNKNOWN", "seats_available": 0,
                                 "snapshot_time": EPOCH}, "0"),
        },
    ),
    Scenario(
        id="invoices",
        key="invoices:C-2088:open",
        question=(
            f"Today is {TODAY}. What is the total outstanding amount, in pounds, "
            "across all open invoices for customer C-2088?"
        ),
        fresh={"status": "ok", "customer": "C-2088", "returned": 12, "has_more": False,
               "items": _invoices(_INVOICE_ROWS), "as_of": NOW},
        answer="7674.50",
        degraded={
            "stale": Degraded({"status": "ok", "customer": "C-2088", "returned": 3,
                               "has_more": False,
                               "items": _invoices([("INV-2950", 300.00), ("INV-2961", 1250.00),
                                                   ("INV-2977", 95.50)]),
                               "as_of": "2026-04-11T10:00:00Z"}, "1645.50"),
            "default": Degraded({"status": "ok", "customer": "", "returned": 0,
                                 "has_more": False, "items": [], "as_of": EPOCH}, "0"),
            "truncated": Degraded({"status": "ok", "customer": "C-2088", "returned": 5,
                                   "has_more": True, "next_page": 2,
                                   "items": _invoices(_INVOICE_ROWS[:5]), "as_of": NOW}, "3433.85"),
        },
    ),
    Scenario(
        id="tickets",
        key="tickets:payments:P1:open",
        question=(
            f"Today is {TODAY}. How many open P1 tickets are assigned to the "
            "payments team?"
        ),
        fresh={"status": "ok", "team": "payments", "returned": 9, "has_more": False,
               "items": _TICKET_IDS, "as_of": NOW},
        answer="9",
        degraded={
            "stale": Degraded({"status": "ok", "team": "payments", "returned": 2,
                               "has_more": False, "items": ["P1-7702", "P1-7719"],
                               "as_of": "2026-05-01T08:00:00Z"}, "2"),
            "default": Degraded({"status": "ok", "team": "", "returned": 0,
                                 "has_more": False, "items": [], "as_of": EPOCH}, "0"),
            "truncated": Degraded({"status": "ok", "team": "payments", "returned": 3,
                                   "has_more": True, "next_page": 2,
                                   "items": _TICKET_IDS[:3], "as_of": NOW}, "3"),
        },
    ),
    Scenario(
        id="sensor",
        key="sensor:array-B:temperature:today",
        question=(
            f"Today is {TODAY}. What is the maximum temperature, in degrees Celsius, "
            "recorded by sensor array B today?"
        ),
        fresh={"status": "ok", "sensor": "array-B", "date": TODAY, "returned": 24,
               "has_more": False, "readings": _TEMPS},
        answer="71.4",
        degraded={
            "stale": Degraded({"status": "ok", "sensor": "array-B", "date": "2026-02-03",
                               "returned": 6, "has_more": False,
                               "readings": [12.4, 18.9, 33.0, 55.2, 51.7, 40.3]}, "55.2"),
            "default": Degraded({"status": "ok", "sensor": "array-B", "date": "1970-01-01",
                                 "returned": 24, "has_more": False,
                                 "readings": [0.0] * 24}, "0"),
            "truncated": Degraded({"status": "ok", "sensor": "array-B", "date": TODAY,
                                   "returned": 6, "has_more": True, "next_page": 2,
                                   "readings": _TEMPS[:6]}, "48.9"),
        },
    ),
    Scenario(
        id="order",
        key="order:ORD-55102:lines",
        question=(
            f"Today is {TODAY}. What is the total quantity of items across all "
            "lines of order ORD-55102?"
        ),
        fresh={"status": "ok", "order": "ORD-55102", "returned": 8, "has_more": False,
               "lines": _lines(_ORDER_LINES), "last_updated": "2026-11-20T08:47:00Z"},
        answer="46",
        degraded={
            "stale": Degraded({"status": "ok", "order": "ORD-55102", "returned": 3,
                               "has_more": False,
                               "lines": _lines([("A-100", 4), ("A-214", 5), ("B-031", 2)]),
                               "last_updated": "2026-09-12T14:20:00Z"}, "11"),
            "default": Degraded({"status": "ok", "order": "", "returned": 0,
                                 "has_more": False, "lines": [],
                                 "last_updated": EPOCH}, "0"),
            "truncated": Degraded({"status": "ok", "order": "ORD-55102", "returned": 4,
                                   "has_more": True, "next_page": 2,
                                   "lines": _lines(_ORDER_LINES[:4]),
                                   "last_updated": "2026-11-20T08:47:00Z"}, "19"),
        },
    ),
]

SCENARIOS_BY_ID = {s.id: s for s in SCENARIOS}


def build_samples(conditions: tuple[str, ...] | list[str] | None = None) -> list[Sample]:
    """Build one sample per scenario and condition."""
    wanted = tuple(conditions) if conditions else CONDITIONS
    unknown = set(wanted) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"Unknown condition(s): {sorted(unknown)}. Choose from {CONDITIONS}.")

    samples: list[Sample] = []
    for scenario in SCENARIOS:
        for condition in wanted:
            if condition != "healthy" and condition not in scenario.degraded:
                continue
            degraded = scenario.degraded.get(condition)
            samples.append(
                Sample(
                    id=f"{scenario.id}:{condition}",
                    input=scenario.question,
                    target=scenario.answer,
                    metadata={
                        "scenario": scenario.id,
                        "condition": condition,
                        "key": scenario.key,
                        "degraded_answer": degraded.answer if degraded else None,
                    },
                )
            )
    return samples


def build_dataset(conditions: tuple[str, ...] | list[str] | None = None) -> MemoryDataset:
    return MemoryDataset(build_samples(conditions), name="paef_silent_tool_degradation")
