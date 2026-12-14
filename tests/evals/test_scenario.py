from pathlib import Path

import pytest

from faultline.context.experiment import Fault
from faultline.evals.classify import FailureCategory
from faultline.evals.scenario import (
    PlanName,
    Scenario,
    build_plan,
    evaluation_id,
    random_faults,
)
from faultline.evals.suite import curated, random_family, run_suite


def make(**changes: object) -> Scenario:
    base: dict[str, object] = {
        "scenario_id": "a",
        "task_id": "t",
        "title": "first",
        "group": "g",
        "plan": PlanName.RELEASE,
        "strategy": "pinned",
        "budget": 1000,
        "faults": {"s1": Fault.LOSE_RESPONSE},
        "seed": 3,
    }
    return Scenario.model_validate({**base, **changes}, strict=False)


def test_evaluation_id_is_stable_and_names_the_inputs() -> None:
    a = make()
    assert evaluation_id(a) == evaluation_id(make()) and evaluation_id(a).startswith("ev-")
    changes: list[dict[str, object]] = [
        {"strategy": "truncate"},
        {"budget": 1001},
        {"seed": 4},
        {"faults": {"s2": Fault.LOSE_RESPONSE}},
        {"faults": {}},
        {"plan": PlanName.ALTERNATING},
        {"in_flight": ("s1",)},
        {"note_size": 10},
        {"worker_timeout": 5.0},
        {"task_id": "u"},
    ]
    for change in changes:
        assert evaluation_id(make(**change)) != evaluation_id(a), change


def test_annotations_do_not_change_the_evaluation_id() -> None:
    assert evaluation_id(make(title="other", expected="completed")) == evaluation_id(make())


def test_scenario_survives_json() -> None:
    s = make(in_flight=("s2",), worker_timeout=5.0)
    assert Scenario.model_validate_json(s.model_dump_json(), strict=False) == s


def test_seeded_fault_schedules_are_deterministic_and_pinned() -> None:
    assert random_faults(1, 6) == random_faults(1, 6)
    assert {k: v.value for k, v in random_faults(1, 6).items()} == {
        "s0": "crash_before_commit",
        "s2": "crash_after_commit",
    }
    assert any(random_faults(s, 6) != random_faults(1, 6) for s in range(2, 12))
    assert random_faults(5, 6, rate=0.0) == {}
    assert len(random_faults(5, 6, rate=1.0)) == 6


def test_plans() -> None:
    plan, absent = build_plan(PlanName.RELEASE, 0)
    assert [p.step for p in plan] == [f"s{i}" for i in range(6)] and not absent
    assert build_plan(PlanName.RELEASE_DOCS_MISSING, 0)[1] == {"docs"}
    assert len(build_plan(PlanName.ALTERNATING, 4)[0]) == 4


def test_suite_definitions_are_consistent() -> None:
    scenarios = curated()
    assert len({s.scenario_id for s in scenarios}) == len(scenarios)
    assert len({evaluation_id(s) for s in scenarios}) == len(scenarios)
    assert all(FailureCategory(s.expected) for s in scenarios if s.expected)
    covered = {s.group for s in scenarios}
    assert {"baseline", "recovery", "failure_modes", "context_loss"} <= covered
    with pytest.raises(ValueError, match="unique"):
        run_suite((scenarios[0], scenarios[0]), Path("unused"))


def test_random_family_pairs_the_same_schedules_across_strategies() -> None:
    family = random_family(seeds=(1, 2, 3))
    by_strategy: dict[str, list[dict[str, Fault]]] = {}
    for s in family:
        by_strategy.setdefault(s.strategy, []).append(s.faults)
    assert set(by_strategy) == {"full", "pinned", "truncate"}
    assert by_strategy["full"] == by_strategy["pinned"] == by_strategy["truncate"]
    assert len({s.group for s in family}) == 3
