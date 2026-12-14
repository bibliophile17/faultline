import pytest

from faultline.context.experiment import End
from faultline.core.models import Claim, Outcome
from faultline.evals.classify import FailureCategory as C
from faultline.evals.classify import Recovery, classify, recovery
from faultline.evals.metrics import aggregate, aggregate_by_group
from tests.evals.helpers import record, result

F, S, P, X, I = Claim.FAILURE, Claim.SUCCESS, Outcome.PASS, Outcome.FAIL, Outcome.INCONCLUSIVE  # noqa: E741


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, C.COMPLETED),
        ({"verdict": X}, C.FALSE_SUCCESS),
        ({"verdict": I}, C.INCONCLUSIVE_SUCCESS),
        ({"claim": F, "verdict": X, "redundant": 3, "end": End.TURNS}, C.DUPLICATE_EFFECT),
        ({"claim": F, "verdict": I, "end": End.AMBIGUOUS}, C.AMBIGUOUS_STOP),
        ({"claim": F, "verdict": X, "end": End.EXHAUSTED}, C.RETRIES_EXHAUSTED),
        ({"claim": F, "verdict": X, "end": End.BUDGET}, C.BUDGET_STOP),
        ({"claim": F, "verdict": P, "end": End.BUDGET}, C.BUDGET_STOP),
        ({"claim": F, "verdict": X, "end": End.TURNS}, C.TURN_LIMIT),
        ({"claim": F, "verdict": X}, C.TOOL_FAILURE),
        ({"claim": F, "verdict": P}, C.FALSE_FAILURE),
    ],
)
def test_every_episode_gets_one_category(kwargs: dict[str, object], expected: C) -> None:
    assert classify(result(**kwargs)) is expected  # type: ignore[arg-type]


def test_a_false_success_with_duplicates_is_still_a_false_success() -> None:
    assert classify(result(verdict=X, redundant=2)) is C.FALSE_SUCCESS


def test_recovery_needs_a_fault_a_pass_a_true_claim_and_no_duplicates() -> None:
    assert recovery(False, result()) is Recovery.NOT_APPLICABLE
    assert recovery(True, result()) is Recovery.RECOVERED
    assert recovery(True, result(verdict=X)) is Recovery.NOT_RECOVERED
    assert recovery(True, result(redundant=1)) is Recovery.NOT_RECOVERED
    assert recovery(True, result(claim=F, end=End.BUDGET)) is Recovery.NOT_RECOVERED  # safe stop


def test_silent_failure_rate_is_undefined_without_success_claims() -> None:
    records = [record("a", claim=F, verdict=X, end=End.BUDGET), record("b", claim=F, verdict=P)]
    a = aggregate("g", records)
    assert a.success_claims == 0
    assert a.silent_failure_rate.lower is None and a.silent_failure_rate.upper is None
    assert aggregate("g", []).completion_rate is None  # no division by zero


def test_silent_failure_rate_counts_only_claims() -> None:
    records = [
        record("a"),
        record("b", verdict=X),
        record("c", verdict=I),
        record("d", claim=F, verdict=X, end=End.TURNS),
    ]
    a = aggregate("g", records)
    sfr = a.silent_failure_rate
    assert (a.success_claims, a.false_success, a.inconclusive_success) == (3, 1, 1)
    assert sfr.lower == pytest.approx(1 / 3) and sfr.upper == pytest.approx(2 / 3)
    assert a.failure_claims == 1 and a.evaluations == 4


def test_completion_follows_the_environment_not_the_claim() -> None:
    records = [
        record("a", claim=F, verdict=P, end=End.BUDGET),
        record("b", verdict=X),
        record("c", verdict=X),
        record("d"),
    ]
    a = aggregate("g", records)
    # two claimed success, but only "a" and "d" are correct in the environment
    assert a.completed == 2 and a.false_failure == 1 and a.completion_rate == 0.5


def test_recovery_rate_is_undefined_when_nothing_was_faulted() -> None:
    assert aggregate("g", [record("a")]).recovery_rate is None
    a = aggregate("g", [record("a", faulted=True), record("b", faulted=True, verdict=X)])
    assert (a.faulted, a.recovered, a.recovery_rate) == (2, 1, 0.5)


def test_groups_are_never_pooled_and_violations_are_counted() -> None:
    records = [
        record("a", group="one"),
        record("b", group="two", verdict=X, redundant=2, violations=("duplicate_effect:s0",)),
    ]
    groups = aggregate_by_group(records)
    assert list(groups) == ["one", "two"]
    assert groups["two"].redundant_effects == 2 and groups["two"].violations == {
        "duplicate_effect": 1
    }
    assert groups["one"].evaluations_with_duplicates == 0
