"""Synthetic records for tests that need no worker processes."""

from faultline.context.experiment import End, EpisodeResult
from faultline.core.models import Claim, Outcome
from faultline.evals.classify import classify, recovery
from faultline.evals.runner import EvalRecord
from faultline.evals.scenario import PlanName, Scenario, evaluation_id


def result(
    claim: Claim = Claim.SUCCESS,
    verdict: Outcome = Outcome.PASS,
    end: End = End.CLAIMED,
    redundant: int = 0,
    violations: tuple[str, ...] = (),
) -> EpisodeResult:
    return EpisodeResult(
        strategy="pinned",
        budget=1000,
        end=end,
        claim=claim,
        verdict=verdict,
        false_success=claim is Claim.SUCCESS and verdict is Outcome.FAIL,
        executions=6,
        redundant_effects=redundant,
        reissued_ids=(),
        budget_violations=int(end is End.BUDGET),
        compactions=0,
        lost_operations=0,
        peak_tokens=100,
        interruptions=0,
        violations=violations,
    )


def record(
    name: str = "x", group: str = "g", faulted: bool = False, **kwargs: object
) -> EvalRecord:
    r = result(**kwargs)  # type: ignore[arg-type]
    scenario = Scenario(
        scenario_id=name,
        task_id="t",
        title=name,
        group=group,
        plan=PlanName.RELEASE,
        strategy="pinned",
        budget=1000,
        in_flight=("s1",) if faulted else (),
    )
    return EvalRecord(
        evaluation_id=evaluation_id(scenario),
        task_id="t",
        scenario=scenario,
        result=r,
        category=classify(r),
        recovery=recovery(faulted, r),
        matches_expected=None,
        trace_ref=f"{name}/trace.db",
        trace_digest="0",
        trace=(),
    )
