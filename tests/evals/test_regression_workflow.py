"""Failed trace -> regression case -> replay, including the ways it must fail."""

import json
from pathlib import Path

import pytest

from faultline.evals.classify import FailureCategory as C
from faultline.evals.regression import (
    PINNED_STATE_FIX,
    Fix,
    affected_guards,
    export_case,
    load_case,
    replay,
)
from faultline.evals.runner import EvalRecord
from faultline.tracing.compare import NormalEvent

Suite = dict[str, EvalRecord]
FIX = PINNED_STATE_FIX
CASES = Path(__file__).parents[1] / "regression" / "cases"


@pytest.fixture(scope="module")
def case_path(suite: Suite, tmp_path_factory: pytest.TempPathFactory) -> Path:
    guards = affected_guards(list(suite.values()), FIX)
    return export_case(suite["loss-truncate"], FIX, guards, tmp_path_factory.mktemp("cases"))


def test_the_case_preserves_task_configuration_seed_faults_and_trace(
    suite: Suite, case_path: Path
) -> None:
    case = load_case(case_path)
    original = suite["loss-truncate"]
    assert case.case_id == "reg-" + original.evaluation_id[3:]
    assert case.scenario == original.scenario  # task, plan, strategy, budget, seed, faults
    assert case.scenario.task_id == "release-2.4" and case.scenario.seed == 0
    assert {k: v.value for k, v in case.scenario.faults.items()} == {"s1": "lose_response"}
    assert case.scenario.worker_timeout == 30.0 and case.scenario.note_size == 400
    assert case.signature.category is C.FALSE_SUCCESS and case.signature.reissued_ids == ("s0.2",)
    assert case.trace == original.trace and case.fix == FIX
    assert case.guards and all(g.strategy == "truncate" for g in case.guards)


def test_export_is_deterministic(suite: Suite, case_path: Path, tmp_path: Path) -> None:
    again = export_case(
        suite["loss-truncate"], FIX, affected_guards(list(suite.values()), FIX), tmp_path
    )
    assert json.loads(again.read_text(encoding="utf-8")) == json.loads(
        case_path.read_text(encoding="utf-8")
    )
    assert b"\r" not in again.read_bytes()


def test_replay_reproduces_the_failure_validates_the_fix_and_guards_successes(
    case_path: Path, tmp_path: Path
) -> None:
    result = replay(load_case(case_path), tmp_path)
    assert result.original_reproduces and result.trace_diff.identical
    assert result.fix_prevents_recurrence and result.fixed_category is C.COMPLETED
    assert result.guards and result.guards_intact and result.passed


def test_only_failures_can_become_regression_cases(suite: Suite, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="failed evaluation"):
        export_case(suite["clean-pinned"], FIX, (), tmp_path)
    useless = Fix(description="no-op", replace_strategy="full", with_strategy="pinned")
    with pytest.raises(ValueError, match="does not change"):
        export_case(suite["loss-truncate"], useless, (), tmp_path)


def test_guards_are_completed_scenarios_the_fix_changes(suite: Suite) -> None:
    guards = affected_guards(list(suite.values()), FIX)
    assert guards and all(suite[g.scenario_id].category is C.COMPLETED for g in guards)
    assert all(g.strategy == "truncate" for g in guards)
    assert "loss-truncate" not in {g.scenario_id for g in guards}


def test_an_inadequate_fix_is_detected(suite: Suite, tmp_path: Path) -> None:
    """Full history is not a fix at this budget: it stops with a budget error instead."""
    bad = Fix(description="full history", replace_strategy="truncate", with_strategy="full")
    path = export_case(
        suite["loss-truncate"], bad, affected_guards(list(suite.values()), bad), tmp_path / "c"
    )
    result = replay(load_case(path), tmp_path / "r")
    assert result.original_reproduces
    assert not result.fix_prevents_recurrence and result.fixed_category is C.BUDGET_STOP
    assert not result.guards_intact and not result.passed


def test_a_failure_that_no_longer_reproduces_is_detected(case_path: Path, tmp_path: Path) -> None:
    case = load_case(case_path)
    signature = case.signature.model_copy(update={"redundant_effects": 0, "reissued_ids": ()})
    changed = replay(case.model_copy(update={"signature": signature}), tmp_path / "a")
    assert not changed.signature_matches and not changed.original_reproduces
    assert not changed.passed
    trace = (*case.trace[:-1], case.trace[-1].model_copy(update={"operation_id": "elsewhere"}))
    drifted = replay(case.model_copy(update={"trace": trace}), tmp_path / "b")
    assert drifted.signature_matches and not drifted.trace_diff.identical
    assert not drifted.original_reproduces
    short = replay(case.model_copy(update={"trace": case.trace[:-3]}), tmp_path / "c")
    assert short.trace_diff.additional and not short.original_reproduces


def test_the_committed_case_still_matches_a_fresh_export(suite: Suite, tmp_path: Path) -> None:
    fresh = export_case(
        suite["loss-truncate"], FIX, affected_guards(list(suite.values()), FIX), tmp_path
    )
    committed = load_case(CASES / fresh.name)
    new = load_case(fresh)
    # Guards in a small suite are a subset of the committed ones, which came from the full suite.
    assert committed.model_copy(update={"guards": ()}) == new.model_copy(update={"guards": ()})
    assert {g.scenario_id for g in new.guards} <= {g.scenario_id for g in committed.guards}
    assert all(isinstance(e, NormalEvent) for e in committed.trace)
