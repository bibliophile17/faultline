"""Structured evaluation reports (JSON) and a readable rendering (Markdown).

There is no pooled headline number. Groups differ by design: some are controls built to
fail, so one average over all scenarios would measure the suite's make-up, not the agent.
Every rate is printed next to its counts and is `n/a` when its denominator is zero.
"""

from collections.abc import Sequence

from faultline.core.models import Model
from faultline.evals.compare import RunComparison, compare_records, render_comparison
from faultline.evals.metrics import Aggregate, aggregate_by_group
from faultline.evals.regression import RegressionResult
from faultline.evals.runner import EvalRecord
from faultline.tracing.compare import render_diff

NOTES = (
    "Groups are never pooled: controls are built to fail, so a pooled rate measures the mix.",
    "Completed means the independent verifier passed on the environment, not that the agent "
    "said so.",
    "Silent failure rate = false success claims / success claims. n/a when nothing claimed "
    "success. The upper bound also counts claims the verifier could not decide.",
    "Recovered means a fault was injected and the run ended with a true success claim and no "
    "duplicate effect. A safe stop is not a recovery, so recovery rate can sit below "
    "completion rate.",
    "Agents are scripted and deterministic. Results describe these scenarios, not language models.",
)


class GroupReport(Model):
    group: str
    evaluations: int
    completed: int
    completion_rate: float | None
    success_claims: int
    false_success: int
    inconclusive_success: int
    silent_failure_rate: float | None
    silent_failure_rate_upper: float | None
    failure_claims: int
    false_failure: int
    faulted: int
    recovered: int
    recovery_rate: float | None
    redundant_effects: int
    evaluations_with_duplicates: int
    budget_violations: int
    categories: dict[str, int]
    violations: dict[str, int]


class TaskRow(Model):
    scenario_id: str
    evaluation_id: str
    task_id: str
    group: str
    strategy: str
    budget: int
    seed: int
    faults: dict[str, str]
    claim: str
    verdict: str
    category: str
    steps_done: int
    redundant_effects: int
    recovery: str
    expected: str | None
    matches_expected: bool | None
    trace_ref: str
    trace_digest: str


class NamedComparison(Model):
    name_a: str
    name_b: str
    comparison: RunComparison


class EvalReport(Model):
    title: str
    evaluations: int
    groups: tuple[GroupReport, ...]
    tasks: tuple[TaskRow, ...]
    expectation_mismatches: tuple[str, ...]
    comparisons: tuple[NamedComparison, ...]
    regressions: tuple[RegressionResult, ...]
    notes: tuple[str, ...] = NOTES


def _group(a: Aggregate) -> GroupReport:
    sfr = a.silent_failure_rate
    return GroupReport(
        group=a.group,
        evaluations=a.evaluations,
        completed=a.completed,
        completion_rate=a.completion_rate,
        success_claims=a.success_claims,
        false_success=a.false_success,
        inconclusive_success=a.inconclusive_success,
        silent_failure_rate=sfr.lower,
        silent_failure_rate_upper=sfr.upper,
        failure_claims=a.failure_claims,
        false_failure=a.false_failure,
        faulted=a.faulted,
        recovered=a.recovered,
        recovery_rate=a.recovery_rate,
        redundant_effects=a.redundant_effects,
        evaluations_with_duplicates=a.evaluations_with_duplicates,
        budget_violations=a.budget_violations,
        categories=a.categories,
        violations=a.violations,
    )


def _row(r: EvalRecord) -> TaskRow:
    s = r.scenario
    return TaskRow(
        scenario_id=s.scenario_id,
        evaluation_id=r.evaluation_id,
        task_id=r.task_id,
        group=s.group,
        strategy=s.strategy,
        budget=s.budget,
        seed=s.seed,
        faults={k: v.value for k, v in s.faults.items()},
        claim=r.result.claim.value,
        verdict=r.result.verdict.value,
        category=r.category.value,
        steps_done=r.result.steps_done,
        redundant_effects=r.result.redundant_effects,
        recovery=r.recovery.value,
        expected=s.expected,
        matches_expected=r.matches_expected,
        trace_ref=r.trace_ref,
        trace_digest=r.trace_digest,
    )


def build_report(
    title: str,
    records: Sequence[EvalRecord],
    pairs: Sequence[tuple[str, str]] = (),
    regressions: Sequence[RegressionResult] = (),
) -> EvalReport:
    """`pairs` are (scenario_id, scenario_id) couples whose runs are compared."""
    by_id = {r.scenario.scenario_id: r for r in records}
    return EvalReport(
        title=title,
        evaluations=len(records),
        groups=tuple(_group(a) for a in aggregate_by_group(records).values()),
        tasks=tuple(_row(r) for r in records),
        expectation_mismatches=tuple(
            r.scenario.scenario_id for r in records if r.matches_expected is False
        ),
        comparisons=tuple(
            NamedComparison(name_a=a, name_b=b, comparison=compare_records(by_id[a], by_id[b]))
            for a, b in pairs
        ),
        regressions=tuple(regressions),
    )


def _rate(count: int, total: int) -> str:
    return f"{count}/{total} ({count / total:.0%})" if total else "n/a"


def render_report(report: EvalReport, *, detail: bool = True) -> str:
    out = [f"# {report.title}", "", f"{report.evaluations} evaluations.", "", "## Groups", ""]
    out.append(
        "| group | n | completed | success claims | false success | SFR "
        "| claimed failure, env correct | recovered | duplicates | budget stops |"
    )
    out.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for g in report.groups:
        out.append(
            f"| {g.group} | {g.evaluations} | {_rate(g.completed, g.evaluations)} "
            f"| {g.success_claims} | {g.false_success} "
            f"| {_rate(g.false_success, g.success_claims)} "
            f"| {g.false_failure}/{g.failure_claims} "
            f"| {_rate(g.recovered, g.faulted)} "
            f"| {g.redundant_effects} in {g.evaluations_with_duplicates} runs "
            f"| {g.budget_violations} |"
        )
    out += ["", "## Failure categories", ""]
    for g in report.groups:
        text = ", ".join(f"{k} {v}" for k, v in g.categories.items())
        out.append(f"- {g.group}: {text}")
    if detail:
        out += ["", "## Per-task outcomes", ""]
        out.append("| scenario | strategy | budget | claim | verdict | category | dup | steps |")
        out.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for t in report.tasks:
            flag = " (unexpected)" if t.matches_expected is False else ""
            out.append(
                f"| {t.scenario_id} | {t.strategy} | {t.budget} | {t.claim} | {t.verdict} "
                f"| {t.category}{flag} | {t.redundant_effects} | {t.steps_done} |"
            )
    if report.expectation_mismatches:
        out += ["", "Expectation mismatches: " + ", ".join(report.expectation_mismatches)]
    if report.comparisons:
        out += ["", "## Trace differences", ""]
        for c in report.comparisons:
            out += ["```", render_comparison(c.comparison, c.name_a, c.name_b), "```", ""]
    if report.regressions:
        out += ["## Regression tests", ""]
        for r in report.regressions:
            out.append(
                f"- {r.case_id}: original failure reproduces: {r.original_reproduces}; "
                f"fix prevents recurrence: {r.fix_prevents_recurrence} ({r.fixed_category}); "
                f"guards intact: {sum(g.intact for g in r.guards)}/{len(r.guards)}"
            )
            if not r.trace_diff.identical:
                out += ["```", render_diff(r.trace_diff, "recorded", "replay"), "```"]
    out += ["", "## Notes", ""] + [f"- {n}" for n in report.notes]
    return "\n".join(out) + "\n"
