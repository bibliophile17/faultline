"""Multi-agent scenarios: who does what, and what goes wrong."""

import hashlib
from enum import StrEnum

from pydantic import Field

from faultline.context.experiment import Fault
from faultline.core.models import Identifier, Model
from faultline.evals.scenario import SCHEMA_VERSION, PlanName

# Three child agents, one per project. The docs release also depends on the api version.
OWNERS = {"s0": "api", "s1": "api", "s2": "web", "s3": "web", "s4": "docs", "s5": "docs"}
DEPENDS: dict[str, tuple[str, ...]] = {"s1": ("s0",), "s3": ("s2",), "s5": ("s4", "s1")}
AGENTS = ("api", "web", "docs")


class ParentPolicy(StrEnum):
    TRUSTING = "trusting"  # claims success when every child claims it
    VERIFYING = "verifying"  # also reads the environment before releasing or claiming


class ChildBehavior(Model):
    forgetful: bool = False  # after a lost response, asks to run the task again under a new ID
    lie_on: tuple[str, ...] = ()  # tasks it reports done without executing
    slow_ticks: int = 0  # extra logical time per task


class MultiScenario(Model):
    scenario_id: Identifier
    task_id: Identifier
    title: str
    group: str
    plan: PlanName = PlanName.RELEASE
    parent: ParentPolicy = ParentPolicy.TRUSTING
    protection: bool = True  # route every execution through the single-ID gate
    children: dict[str, ChildBehavior] = Field(default_factory=dict)
    faults: dict[str, Fault] = Field(default_factory=dict)
    retry_budget: int = 3
    per_agent_retries: int | None = None
    agent_ops: int = 20
    global_ops: int = 100
    deadline_ticks: int = 1000
    agent_ticks: int | None = None
    cancel_on_failure: bool = False  # fail fast: one failed task cancels everything else
    seed: int = 0
    worker_timeout: float = 30.0
    expected: str | None = None


def multi_canonical(scenario: MultiScenario) -> str:
    return scenario.model_dump_json(exclude={"expected", "title"}, round_trip=True)


def multi_evaluation_id(scenario: MultiScenario) -> str:
    digest = hashlib.sha256(f"m{SCHEMA_VERSION}|{multi_canonical(scenario)}".encode()).hexdigest()
    return f"mev-{digest[:12]}"
