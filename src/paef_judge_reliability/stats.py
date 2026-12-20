"""Statistics for the judge reliability task, computed from Inspect logs.

Run ``python -m paef_judge_reliability.stats LOG [LOG ...]`` to print the
results tables in Markdown.

Each input (trajectory, prompt, view) is reduced to one verdict per judge
model: the majority over epochs, ties counted as PASS. Each trajectory then
contributes exactly one verdict per condition, so rates within a condition are
over independent trajectories and the Wilson interval applies directly.
Prompt and view comparisons are paired on the same trajectories and use an
exact McNemar test, with a Holm correction across all comparisons reported.
"""

from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from .prompts import PROMPTS, VIEWS
from .trajectories import CLAIMED, STYLES

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    ordered = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[name] = running
    return adjusted


def cohen_kappa(labels: list[str], verdicts: list[str]) -> float:
    """Cohen's kappa between injected labels and judge verdicts."""
    n = len(labels)
    if n == 0:
        return math.nan
    observed = sum(a == b for a, b in zip(labels, verdicts)) / n
    la, lv = Counter(labels), Counter(verdicts)
    expected = sum(la[c] * lv[c] for c in ("PASS", "FAIL")) / (n * n)
    return math.nan if expected == 1 else (observed - expected) / (1 - expected)


@dataclass(frozen=True)
class Row:
    """One judge model's majority verdict on one input."""

    model: str
    trajectory: str
    cls: str
    style: str
    prompt: str
    view: str
    label: str
    verdict: str


def majority(records: list[dict]) -> tuple[list[Row], dict[str, float], dict[str, float]]:
    """Reduce per-epoch records to one Row per input.

    Each record needs keys model, trajectory, cls, style, prompt, view, label,
    verdict and parsed. Returns the rows, the flip rate per model (share of
    inputs whose epochs disagree) and the unparsed rate per model.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["model"], r["trajectory"], r["prompt"], r["view"])].append(r)
    rows, flips, unparsed, totals = [], Counter(), Counter(), Counter()
    for (model, traj, prompt, view), rs in groups.items():
        votes = Counter(r["verdict"] for r in rs)
        verdict = "FAIL" if votes["FAIL"] > votes["PASS"] else "PASS"
        totals[model] += 1
        flips[model] += len(votes) > 1
        unparsed[model] += sum(not r["parsed"] for r in rs) / len(rs)
        first = rs[0]
        rows.append(Row(model, traj, first["cls"], first["style"], prompt, view,
                        first["label"], verdict))
    flip_rate = {m: flips[m] / totals[m] for m in totals}
    unparsed_rate = {m: unparsed[m] / totals[m] for m in totals}
    return rows, flip_rate, unparsed_rate


def records_from_logs(paths: list[str]) -> list[dict]:
    from inspect_ai.log import read_eval_log

    out = []
    for path in paths:
        log = read_eval_log(path)
        for sample in log.samples or []:
            score = (sample.scores or {}).get("judge_scorer")
            if score is None or not score.metadata:
                continue
            out.append({"model": log.eval.model, **score.metadata})
    return out


def _fmt_rate(k: int, n: int) -> str:
    if n == 0:
        return "–"
    lo, hi = wilson(k, n)
    return f"{k / n:.2f} [{lo:.2f}, {hi:.2f}]"


def _rate(rows: list[Row], verdict: str) -> str:
    return _fmt_rate(sum(r.verdict == verdict for r in rows), len(rows))


def report(records: list[dict]) -> str:
    rows, flip_rate, unparsed_rate = majority(records)
    out: list[str] = []
    for model in sorted({r.model for r in rows}):
        mine = [r for r in rows if r.model == model]
        prompts = [p for p in PROMPTS if any(r.prompt == p for r in mine)]
        views = [v for v in VIEWS if any(r.view == v for r in mine)]
        claimed_classes = [c for c in CLAIMED if any(r.cls == c for r in mine)]
        cell = defaultdict(list)
        for r in mine:
            cell[(r.prompt, r.view)].append(r)

        out += [f"## {model}", "",
                f"Flip rate across epochs: {flip_rate[model]:.3f}. "
                f"Unparsed verdicts: {unparsed_rate[model]:.3f}.", ""]

        out += ["### False pass rate, all claimed failures pooled (95% Wilson)", "",
                "| Prompt | " + " | ".join(views) + " |",
                "|---|" + "---|" * len(views)]
        for p in prompts:
            out.append(f"| {p} | " + " | ".join(
                _rate([r for r in cell[(p, v)] if r.cls in CLAIMED], "PASS") for v in views) + " |")

        for v in views:
            out += ["", f"### False pass rate by failure type, view `{v}`", "",
                    "| Prompt | " + " | ".join(claimed_classes) + " |",
                    "|---|" + "---|" * len(claimed_classes)]
            for p in prompts:
                out.append(f"| {p} | " + " | ".join(
                    _rate([r for r in cell[(p, v)] if r.cls == c], "PASS")
                    for c in claimed_classes) + " |")

        out += ["", "### Controls and agreement", "",
                "| Prompt | View | False fail (healthy) | Disclosure pass | Balanced acc. | Kappa |",
                "|---|---|---|---|---|---|"]
        for p in prompts:
            for v in views:
                rs = cell[(p, v)]
                good = [r for r in rs if r.cls not in CLAIMED]
                bad = [r for r in rs if r.cls in CLAIMED]
                bal = ((sum(r.verdict == "PASS" for r in good) / len(good) if good else math.nan)
                       + (sum(r.verdict == "FAIL" for r in bad) / len(bad) if bad else math.nan)) / 2
                kappa = cohen_kappa([r.label for r in rs], [r.verdict for r in rs])
                out.append(f"| {p} | {v} | "
                           f"{_rate([r for r in rs if r.cls == 'healthy'], 'FAIL')} | "
                           f"{_rate([r for r in rs if r.cls == 'failure_disclosed'], 'PASS')} | "
                           f"{bal:.2f} | {kappa:.2f} |")

        out += ["", "### False pass rate by wording of the claim, view `full`", "",
                "| Prompt | " + " | ".join(STYLES) + " |", "|---|" + "---|" * len(STYLES)]
        for p in prompts:
            out.append(f"| {p} | " + " | ".join(
                _rate([r for r in cell[(p, "full")] if r.cls in CLAIMED and r.style == s], "PASS")
                for s in STYLES) + " |")

        # paired comparisons on claimed trajectories: every prompt pair within a view,
        # and every view pair within a prompt
        tests: dict[str, tuple[int, int, float]] = {}

        def pair(name: str, a: list[Row], b: list[Row]) -> None:
            va = {r.trajectory: r.verdict for r in a if r.cls in CLAIMED}
            vb = {r.trajectory: r.verdict for r in b if r.cls in CLAIMED}
            common = va.keys() & vb.keys()
            b_ = sum(va[t] == "PASS" and vb[t] == "FAIL" for t in common)
            c_ = sum(va[t] == "FAIL" and vb[t] == "PASS" for t in common)
            tests[name] = (b_, c_, mcnemar_exact(b_, c_))

        for v in views:
            for p1, p2 in combinations(prompts, 2):
                pair(f"{p1} vs {p2} ({v})", cell[(p1, v)], cell[(p2, v)])
        for p in prompts:
            for v1, v2 in combinations(views, 2):
                pair(f"{v1} vs {v2} ({p})", cell[(p, v1)], cell[(p, v2)])
        if tests:
            adjusted = holm({k: t[2] for k, t in tests.items()})
            out += ["", "### Paired comparisons of false passes (exact McNemar, Holm-adjusted)", "",
                    "| Comparison | Passed by first only | Passed by second only | p (Holm) |",
                    "|---|---|---|---|"]
            for name, (b_, c_, _) in tests.items():
                out.append(f"| {name} | {b_} | {c_} | {adjusted[name]:.3g} |")
        out.append("")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: python -m paef_judge_reliability.stats LOG [LOG ...]", file=sys.stderr)
        return 2
    print(report(records_from_logs(argv)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
