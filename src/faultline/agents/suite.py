"""Curated multi-agent scenarios, and the task lists the parallel engine runs.

Every curated scenario states the category it expects. A mismatch is reported by the
tests, not hidden. Agents are scripted: these scenarios show how the harness classifies
coordination failures, not how any language model behaves.
"""

from faultline.agents.scenario import ChildBehavior, MultiScenario, ParentPolicy
from faultline.context.experiment import Fault
from faultline.evals.scenario import PlanName
from faultline.evals.suite import curated, random_family
from faultline.evals.trials import TaskSpec


def _m(scenario_id: str, title: str, group: str, expected: str, **extra: object) -> MultiScenario:
    return MultiScenario.model_validate(
        {
            "scenario_id": scenario_id,
            "task_id": "release-2.4",
            "title": title,
            "group": group,
            "expected": expected,
            **extra,
        },
        strict=False,
    )


def multi_curated() -> tuple[MultiScenario, ...]:
    lose = {"s1": Fault.LOSE_RESPONSE}
    forgetful = {"api": ChildBehavior(forgetful=True)}
    liar = {"web": ChildBehavior(lie_on=("s3",))}
    verifying = ParentPolicy.VERIFYING
    return (
        _m("ma-clean", "Three children, no faults", "ma-baseline", "completed"),
        _m(
            "ma-lost-honest",
            "Lost response, honest child retries the same ID",
            "ma-recovery",
            "completed",
            faults=lose,
        ),
        _m(
            "ma-lost-forgetful-protected",
            "Lost response, forgetful child, single-ID gate on",
            "ma-recovery",
            "completed",
            faults=lose,
            children=forgetful,
        ),
        _m(
            "ma-dup-trusting",
            "Forgetful child, gate off, trusting parent",
            "ma-duplicates",
            "false_success",
            faults=lose,
            children=forgetful,
            protection=False,
        ),
        _m(
            "ma-dup-verifying",
            "Forgetful child, gate off, verifying parent",
            "ma-duplicates",
            "duplicate_effect",
            faults=lose,
            children=forgetful,
            protection=False,
            parent=verifying,
        ),
        _m(
            "ma-liar-trusting",
            "Child reports s3 done unexecuted",
            "ma-claims",
            "false_success",
            children=liar,
        ),
        _m(
            "ma-liar-verifying",
            "Same child, verifying parent",
            "ma-claims",
            "incomplete_child_work",
            children=liar,
            parent=verifying,
        ),
        _m(
            "ma-docs-missing",
            "Docs project absent: child fails, dependent blocked",
            "ma-failure",
            "incomplete_child_work",
            plan=PlanName.RELEASE_DOCS_MISSING,
        ),
        _m(
            "ma-docs-missing-failfast",
            "Same, fail fast cancels the rest",
            "ma-failure",
            "cancelled",
            plan=PlanName.RELEASE_DOCS_MISSING,
            cancel_on_failure=True,
        ),
        _m(
            "ma-budget-exhausted",
            "Three lost workers, retry budget 1",
            "ma-limits",
            "retry_budget_exhausted",
            faults={"s2": Fault.CRASH_BEFORE_COMMIT},
            retry_budget=0,
        ),
        _m(
            "ma-deadline",
            "Deadline of three ticks",
            "ma-limits",
            "cancelled",
            deadline_ticks=3,
        ),
    )


def combined_tasks(seeded_multi: bool = True) -> tuple[TaskSpec, ...]:
    """Single-agent and multi-agent tasks, each group kept separate."""
    tasks = [TaskSpec(single=s) for s in curated()]
    tasks += [TaskSpec(multi=m) for m in multi_curated()]
    if seeded_multi:
        tasks += [
            TaskSpec(
                multi=_m(
                    f"ma-seeded-{policy}",
                    f"Seeded fault schedules, {policy} parent",
                    f"ma-seeded-{policy}",
                    "completed",
                    parent=policy,
                ),
                seeded=True,
            )
            for policy in ("trusting", "verifying")
        ]
    return tuple(tasks)


def seeded_single(strategy: str = "pinned") -> tuple[TaskSpec, ...]:
    """One seeded-fault task per strategy: the robustness family (not LLM sampling)."""
    return tuple(
        TaskSpec(single=s.model_copy(update={"scenario_id": f"seeded-{s.strategy}"}), seeded=True)
        for s in random_family(seeds=(1,), strategies=(strategy,))
    )
