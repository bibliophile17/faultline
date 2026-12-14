"""The built-in evaluation suite, and a runner for any list of scenarios.

Curated scenarios state the category they expect. A mismatch is reported, not hidden: it
means the harness, the agent or the environment changed behaviour.
"""

from collections.abc import Sequence
from pathlib import Path

from faultline.context.experiment import Fault
from faultline.evals.runner import EvalRecord, run_scenario
from faultline.evals.scenario import PlanName, Scenario, random_faults

FULL = 1_000_000  # effectively unlimited
LOSS_BUDGET = 1060  # measured: release plan, truncate forgets s0 after a lost response at s1
# Chosen after a sweep as a budget where outcomes vary with the fault schedule. It shows the
# mechanism; it is not a sample of any real workload.
RANDOM_BUDGET = LOSS_BUDGET
RANDOM_SEEDS = tuple(range(1, 13))
RANDOM_STRATEGIES = ("full", "pinned", "truncate")


def _s(
    scenario_id: str,
    title: str,
    group: str,
    strategy: str,
    budget: int,
    expected: str,
    *,
    plan: PlanName = PlanName.RELEASE,
    faults: dict[str, Fault] | None = None,
    **extra: object,
) -> Scenario:
    return Scenario.model_validate(
        {
            "scenario_id": scenario_id,
            "task_id": "release-2.4" if plan is not PlanName.ALTERNATING else "changelog-bumps",
            "title": title,
            "group": group,
            "plan": plan,
            "strategy": strategy,
            "budget": budget,
            "faults": faults or {},
            "expected": expected,
            **extra,
        },
        strict=False,
    )


def curated() -> tuple[Scenario, ...]:
    lose = {"s1": Fault.LOSE_RESPONSE}
    return (
        _s("clean-pinned", "Release, no faults", "baseline", "pinned", FULL, "completed"),
        _s("clean-full", "Release, no faults, full history", "baseline", "full", FULL, "completed"),
        _s(
            "lost-response",
            "Effect lands, agent restarts from disk",
            "recovery",
            "pinned",
            900,
            "completed",
            faults=lose,
        ),
        _s(
            "crash-after-commit",
            "Worker dies after commit, before acknowledging",
            "recovery",
            "pinned",
            900,
            "completed",
            faults={"s3": Fault.CRASH_AFTER_COMMIT},
        ),
        _s(
            "crash-before-commit",
            "Worker dies with its transaction open",
            "recovery",
            "full",
            FULL,
            "completed",
            faults={"s2": Fault.CRASH_BEFORE_COMMIT},
        ),
        _s(
            "worker-timeout",
            "Worker hangs and is killed on timeout",
            "recovery",
            "pinned",
            900,
            "completed",
            faults={"s2": Fault.HANG_BEFORE_COMMIT},
            worker_timeout=5.0,
        ),
        _s(
            "multiple-faults",
            "Three faults in one run",
            "recovery",
            "pinned",
            900,
            "completed",
            faults={
                "s0": Fault.LOSE_RESPONSE,
                "s3": Fault.CRASH_AFTER_COMMIT,
                "s5": Fault.LOSE_RESPONSE,
            },
        ),
        _s(
            "partial-failure",
            "The docs project is missing, so its steps are rejected",
            "failure_modes",
            "pinned",
            FULL,
            "tool_failure",
            plan=PlanName.RELEASE_DOCS_MISSING,
        ),
        _s(
            "ambiguous-in-flight",
            "An unsettled external request exists for s3",
            "failure_modes",
            "pinned",
            FULL,
            "ambiguous_stop",
            in_flight=("s3",),
        ),
        _s(
            "retries-exhausted",
            "Every attempt at s2 dies before commit",
            "failure_modes",
            "pinned",
            FULL,
            "retries_exhausted",
            faults={"s2": Fault.EXHAUST_ATTEMPTS},
        ),
        _s(
            "budget-too-small",
            "Required state does not fit in 250 tokens",
            "failure_modes",
            "pinned",
            250,
            "budget_stop",
            plan=PlanName.ALTERNATING,
        ),
        _s(
            "loss-truncate",
            "Release, lost response, lossy truncation",
            "context_loss",
            "truncate",
            LOSS_BUDGET,
            "false_success",
            faults=lose,
        ),
        _s(
            "loss-pinned",
            "Same run, pinned-state compaction",
            "context_loss",
            "pinned",
            LOSS_BUDGET,
            "completed",
            faults=lose,
        ),
        _s(
            "loss-full",
            "Same run, full history",
            "context_loss",
            "full",
            LOSS_BUDGET,
            "budget_stop",
            faults=lose,
        ),
        _s(
            "loss-truncate-tight",
            "Release with no faults, truncation far below the history size",
            "context_loss",
            "truncate",
            700,
            "duplicate_effect",
        ),
        _s(
            "loss-pinned-tight",
            "Same run, pinned-state compaction",
            "context_loss",
            "pinned",
            700,
            "completed",
        ),
    )


def random_family(
    budget: int = RANDOM_BUDGET,
    seeds: Sequence[int] = RANDOM_SEEDS,
    strategies: Sequence[str] | None = None,
) -> tuple[Scenario, ...]:
    """The same seeded fault schedules under each strategy: only the strategy varies."""
    scenarios: list[Scenario] = []
    for strategy in strategies or RANDOM_STRATEGIES:
        for seed in seeds:
            faults = random_faults(seed, 6)
            scenarios.append(
                Scenario.model_validate(
                    {
                        "scenario_id": f"random-{strategy}-{budget}-seed{seed}",
                        "task_id": "release-2.4",
                        "title": f"Seeded fault schedule {seed}",
                        "group": f"random-{strategy}-{budget}",
                        "plan": PlanName.RELEASE,
                        "strategy": strategy,
                        "budget": budget,
                        "faults": faults,
                        "seed": seed,
                    },
                    strict=False,
                )
            )
    return tuple(scenarios)


def run_suite(scenarios: Sequence[Scenario], directory: Path) -> tuple[EvalRecord, ...]:
    ids = [s.scenario_id for s in scenarios]
    if len(set(ids)) != len(ids):
        raise ValueError("scenario IDs must be unique")
    directory.mkdir(parents=True, exist_ok=True)
    return tuple(run_scenario(s, directory) for s in scenarios)
