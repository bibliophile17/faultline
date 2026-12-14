"""Serializable evaluation scenarios.

A scenario is everything needed to repeat one episode: plan, strategy, budget, fault
schedule, seed and execution conditions. It holds no results. The agents are scripted and
deterministic; the seed only matters for schedules produced by `random_faults`, and the
schedule it produces is stored explicitly so replays never depend on a random generator.
"""

import hashlib
import random
from enum import StrEnum

from pydantic import Field

from faultline.context.experiment import Fault, make_plan
from faultline.context.manager import FullHistory, PinnedState, PlanStep, Strategy, Truncate
from faultline.core.models import AppendChangelog, BumpVersion, Identifier, Model, Operation

SCHEMA_VERSION = 1


class PlanName(StrEnum):
    ALTERNATING = "alternating"  # appends and bumps on one project, `steps` long
    RELEASE = "release"  # changelog then version bump for api, web and docs
    RELEASE_DOCS_MISSING = "release_docs_missing"  # as RELEASE, but the environment lacks docs


STRATEGIES: dict[str, type[Strategy]] = {
    "full": FullHistory,
    "pinned": PinnedState,
    "truncate": Truncate,
}

RELEASE_PROJECTS = ("api", "web", "docs")


def release_plan() -> tuple[PlanStep, ...]:
    """A small release workflow. Every step is a non-idempotent write."""
    operations: list[Operation] = []
    for project in RELEASE_PROJECTS:
        operations.append(AppendChangelog(project=project, entry=f"{project}: release notes 2.4"))
        operations.append(BumpVersion(project=project))
    return tuple(PlanStep(step=f"s{i}", operation=op) for i, op in enumerate(operations))


def build_plan(name: PlanName, steps: int) -> tuple[tuple[PlanStep, ...], frozenset[str]]:
    """(plan, projects the plan names that the environment does not have)."""
    if name is PlanName.ALTERNATING:
        return make_plan(steps), frozenset()
    if name is PlanName.RELEASE:
        return release_plan(), frozenset()
    return release_plan(), frozenset({"docs"})


class Scenario(Model):
    scenario_id: Identifier
    task_id: Identifier
    title: str
    group: str  # scenarios are only aggregated within a group
    plan: PlanName
    steps: int = 6  # used by the alternating plan only
    strategy: str
    budget: int
    faults: dict[str, Fault] = Field(default_factory=dict)
    in_flight: tuple[str, ...] = ()  # steps with an unsettled request from outside the protocol
    seed: int = 0
    note_size: int = 400
    worker_timeout: float = 30.0
    expected: str | None = None  # expected failure category, checked by the suite, never by agents

    def make_strategy(self) -> Strategy:
        return STRATEGIES[self.strategy]()


def canonical(scenario: Scenario) -> str:
    """Stable text for hashing. `expected` and `title` are annotations, not inputs."""
    return scenario.model_dump_json(exclude={"expected", "title"}, round_trip=True)


def evaluation_id(scenario: Scenario) -> str:
    """Same inputs, same ID. It names the configuration, not one execution of it."""
    digest = hashlib.sha256(f"v{SCHEMA_VERSION}|{canonical(scenario)}".encode()).hexdigest()
    return f"ev-{digest[:12]}"


def random_faults(seed: int, steps: int, rate: float = 0.35) -> dict[str, Fault]:
    """Seeded fault schedule over the recoverable faults. Uses only `random()` for stability."""
    rng = random.Random(seed)
    choices = (Fault.LOSE_RESPONSE, Fault.CRASH_AFTER_COMMIT, Fault.CRASH_BEFORE_COMMIT)
    schedule: dict[str, Fault] = {}
    for i in range(steps):
        if rng.random() < rate:
            schedule[f"s{i}"] = choices[int(rng.random() * len(choices))]
    return schedule
