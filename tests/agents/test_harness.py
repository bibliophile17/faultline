import pytest

from faultline.agents.harness import MultiRecord, run_multi
from faultline.agents.limits import CancelToken, RetryBudget
from faultline.agents.scenario import ChildBehavior, ParentPolicy, multi_evaluation_id
from faultline.agents.suite import multi_curated
from faultline.context.experiment import Fault
from faultline.core.models import Claim, Outcome
from faultline.tracing.events import EventKind, read_events


def kinds(record: MultiRecord) -> list[str]:
    return [e.kind.value for e in record.trace]


# --- curated scenarios -----------------------------------------------------------------


@pytest.mark.parametrize("scenario", multi_curated(), ids=lambda s: s.scenario_id)
def test_curated_scenario_gets_its_expected_category(scenario, curated_runs) -> None:  # type: ignore[no-untyped-def]
    record = curated_runs[scenario.scenario_id]
    assert record.category.value == scenario.expected
    assert record.matches_expected is True
    # verifier violations appear exactly when the environment fails verification
    assert bool(record.result.violations) == (record.result.verdict is Outcome.FAIL)


def test_clean_run_delegates_everything_and_agrees_with_the_environment(curated_runs) -> None:  # type: ignore[no-untyped-def]
    r = curated_runs["ma-clean"].result
    assert (r.claim, r.verdict, r.steps_done, r.operations) == (Claim.SUCCESS, Outcome.PASS, 6, 6)
    assert r.retries_used == 0 and r.redundant_effects == 0 and not r.false_success
    assert {t.agent for t in r.tasks} == {"api", "web", "docs"}


def test_a_lost_response_is_retried_under_the_same_id(curated_runs) -> None:  # type: ignore[no-untyped-def]
    r = curated_runs["ma-lost-honest"].result
    assert r.verdict is Outcome.PASS and r.redundant_effects == 0 and not r.reissued_ids


def test_single_id_gate_blocks_the_forgetful_childs_new_id(curated_runs) -> None:  # type: ignore[no-untyped-def]
    r = curated_runs["ma-lost-forgetful-protected"].result
    assert r.duplicates_blocked == 1 and r.redundant_effects == 0 and r.verdict is Outcome.PASS
    assert "agent_duplicate_blocked" in kinds(curated_runs["ma-lost-forgetful-protected"])


def test_without_the_gate_a_new_id_causes_a_duplicate_the_trusting_parent_misses(  # type: ignore[no-untyped-def]
    curated_runs,
) -> None:
    r = curated_runs["ma-dup-trusting"].result
    assert r.reissued_ids and r.redundant_effects == 1
    assert r.claim is Claim.SUCCESS and r.verdict is Outcome.FAIL and r.false_success
    assert r.duplicates_blocked == 0


def test_a_verifying_parent_withholds_the_claim_and_blocks_dependents(curated_runs) -> None:  # type: ignore[no-untyped-def]
    r = curated_runs["ma-dup-verifying"].result
    assert r.claim is Claim.FAILURE and not r.false_success and r.redundant_effects == 1
    status = {t.task: t.status.value for t in r.tasks}
    assert status["s1"] == "failed" and status["s5"] == "blocked"


def test_unsupported_child_claims_are_detected_not_believed(curated_runs) -> None:  # type: ignore[no-untyped-def]
    trusting, verifying = curated_runs["ma-liar-trusting"], curated_runs["ma-liar-verifying"]
    assert trusting.result.unsupported_claims == ("s3",) and trusting.result.false_success
    assert verifying.result.claim is Claim.FAILURE and not verifying.result.false_success
    assert "web" in verifying.result.incomplete_children


def test_failed_child_blocks_only_its_dependents(curated_runs) -> None:  # type: ignore[no-untyped-def]
    r = curated_runs["ma-docs-missing"].result
    status = {t.task: t.status.value for t in r.tasks}
    assert status["s4"] == "failed" and status["s5"] == "blocked"
    assert status["s0"] == status["s1"] == status["s2"] == status["s3"] == "done"
    assert r.claim is Claim.FAILURE and "docs" in r.incomplete_children


def test_fail_fast_cancels_everything_else_with_a_reason(curated_runs) -> None:  # type: ignore[no-untyped-def]
    r = curated_runs["ma-docs-missing-failfast"].result
    assert r.cancelled == "s4 failed"
    assert "agent_cancelled" in kinds(curated_runs["ma-docs-missing-failfast"])


def test_deadline_cancels_at_a_logical_tick(curated_runs) -> None:  # type: ignore[no-untyped-def]
    r = curated_runs["ma-deadline"].result
    assert r.cancelled == "deadline reached" and r.steps_done == 3


# --- limits and budgets ----------------------------------------------------------------


def test_retry_budget_is_shared_and_enforced_before_launching(run) -> None:  # type: ignore[no-untyped-def]
    faults = {"s0": Fault.CRASH_BEFORE_COMMIT, "s2": Fault.CRASH_BEFORE_COMMIT}
    tight = run(faults=faults, retry_budget=1)
    assert tight.category.value == "retry_budget_exhausted"
    assert tight.result.retries_used == 1 and tight.result.retry_denials >= 1
    enough = run(faults=faults, retry_budget=4)
    assert enough.category.value == "completed" and enough.result.retries_used >= 2


def test_per_agent_cap_applies_even_when_the_pool_has_room(run) -> None:  # type: ignore[no-untyped-def]
    r = run(faults={"s0": Fault.CRASH_BEFORE_COMMIT}, retry_budget=10, per_agent_retries=0)
    assert r.category.value == "retry_budget_exhausted"
    assert r.result.retries_used == 0


def test_global_and_agent_operation_limits_stop_the_run(run) -> None:  # type: ignore[no-untyped-def]
    assert run(global_ops=3).result.operations <= 3
    assert run(global_ops=3).category.value != "completed"
    assert run(agent_ops=1).category.value != "completed"


def test_agent_tick_limit_applies_to_a_slow_child(run) -> None:  # type: ignore[no-untyped-def]
    r = run(agent_ticks=1, children={"web": ChildBehavior(slow_ticks=5)})
    assert r.category.value == "incomplete_child_work" and "web" in r.result.incomplete_children


def test_unit_budget_and_token() -> None:
    b = RetryBudget(3, per_agent=2)
    assert b.available("a") == 2
    b.consume("a", 2)
    assert b.available("a") == 0 and b.available("b") == 1
    with pytest.raises(ValueError):
        b.consume("a", 1)
    with pytest.raises(ValueError):
        RetryBudget(-1)
    t = CancelToken()
    assert t.cancel("first") and not t.cancel("second") and t.reason == "first"


# --- traces, ids, determinism ----------------------------------------------------------


def test_trace_shows_delegation_results_and_the_parent_decision(curated_runs) -> None:  # type: ignore[no-untyped-def]
    k = kinds(curated_runs["ma-clean"])
    assert k.count("agent_delegated") == 3
    assert "agent_result" in k and "parent_decision" in k and k[-1] == "multi_episode"
    assert k.index("agent_delegated") < k.index("parent_decision")


def test_trace_is_deterministic_across_runs(tmp_path) -> None:  # type: ignore[no-untyped-def]
    scenario = next(s for s in multi_curated() if s.scenario_id == "ma-lost-forgetful-protected")
    a = run_multi(scenario, tmp_path / "a")
    b = run_multi(scenario, tmp_path / "b")
    assert a.trace_digest == b.trace_digest and a.result == b.result


def test_run_directory_is_private_and_never_reused(tmp_path) -> None:  # type: ignore[no-untyped-def]
    scenario = multi_curated()[0]
    record = run_multi(scenario, tmp_path)
    assert (tmp_path / record.evaluation_id / "env.db").is_file()
    assert read_events(tmp_path / record.evaluation_id / "trace.db")
    with pytest.raises(FileExistsError):
        run_multi(scenario, tmp_path)


def test_evaluation_id_covers_inputs_but_not_annotations() -> None:
    s = multi_curated()[0]
    assert multi_evaluation_id(s) == multi_evaluation_id(s.model_copy(update={"title": "x"}))
    assert multi_evaluation_id(s) == multi_evaluation_id(s.model_copy(update={"expected": "y"}))
    for change in (
        {"protection": False},
        {"retry_budget": 9},
        {"parent": ParentPolicy.VERIFYING},
        {"seed": 1},
        {"faults": {"s1": Fault.LOSE_RESPONSE}},
    ):
        assert multi_evaluation_id(s) != multi_evaluation_id(s.model_copy(update=change))


def test_new_event_kinds_exist_and_old_ones_are_unchanged() -> None:
    for name in (
        "AGENT_DELEGATED",
        "AGENT_ATTEMPT",
        "AGENT_RETRY",
        "AGENT_RESULT",
        "AGENT_BLOCKED",
        "AGENT_CANCELLED",
        "AGENT_DUPLICATE_BLOCKED",
        "PARENT_DECISION",
        "MULTI_EPISODE",
    ):
        assert hasattr(EventKind, name)
    assert EventKind.WORKER_EXITED.value == "worker_exited"
