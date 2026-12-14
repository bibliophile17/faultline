"""Silent failure rate with its denominator, and aggregates over evaluation records.

Aggregates are per group and always carry their counts. There is deliberately no pooled
figure across groups: groups include controls that are built to fail.
"""

from collections import Counter
from collections.abc import Iterable, Sequence

from faultline.core.models import Claim, Episode, Model, Outcome
from faultline.evals.classify import Recovery
from faultline.evals.runner import EvalRecord


class SilentFailureRate(Model):
    false_claims: int
    inconclusive_claims: int
    success_claims: int
    episodes: int

    @property
    def lower(self) -> float | None:
        """Undefined (None), not zero, when nothing claimed success."""
        return self.false_claims / self.success_claims if self.success_claims else None

    @property
    def upper(self) -> float | None:
        if not self.success_claims:
            return None
        return (self.false_claims + self.inconclusive_claims) / self.success_claims


def silent_failure_rate(episodes: Iterable[Episode]) -> SilentFailureRate:
    items = list(episodes)
    claims = [e for e in items if e.report.claim is Claim.SUCCESS]
    return SilentFailureRate(
        false_claims=sum(e.false_success for e in claims),
        inconclusive_claims=sum(e.verdict.outcome is Outcome.INCONCLUSIVE for e in claims),
        success_claims=len(claims),
        episodes=len(items),
    )


class Aggregate(Model):
    """Counts first; every rate states its denominator and is None when that is zero."""

    group: str
    evaluations: int
    completed: int  # verifier PASS, whatever the agent claimed
    success_claims: int
    false_success: int
    inconclusive_success: int
    failure_claims: int
    false_failure: int  # claimed failure, environment correct
    faulted: int  # evaluations with an injected fault or ambiguous precondition
    recovered: int
    redundant_effects: int  # duplicate effects, summed
    evaluations_with_duplicates: int
    budget_violations: int
    categories: dict[str, int]
    violations: dict[str, int]  # verifier findings by kind, summed

    @property
    def completion_rate(self) -> float | None:
        return self.completed / self.evaluations if self.evaluations else None

    @property
    def silent_failure_rate(self) -> SilentFailureRate:
        return SilentFailureRate(
            false_claims=self.false_success,
            inconclusive_claims=self.inconclusive_success,
            success_claims=self.success_claims,
            episodes=self.evaluations,
        )

    @property
    def recovery_rate(self) -> float | None:
        return self.recovered / self.faulted if self.faulted else None


def aggregate(group: str, records: Sequence[EvalRecord]) -> Aggregate:
    claims = [r for r in records if r.result.claim is Claim.SUCCESS]
    failures = [r for r in records if r.result.claim is Claim.FAILURE]
    kinds = Counter(v.split(":")[0] for r in records for v in r.result.violations)
    return Aggregate(
        group=group,
        evaluations=len(records),
        completed=sum(r.completed for r in records),
        success_claims=len(claims),
        false_success=sum(r.result.false_success for r in claims),
        inconclusive_success=sum(r.result.verdict is Outcome.INCONCLUSIVE for r in claims),
        failure_claims=len(failures),
        false_failure=sum(r.completed for r in failures),
        faulted=sum(r.recovery is not Recovery.NOT_APPLICABLE for r in records),
        recovered=sum(r.recovery is Recovery.RECOVERED for r in records),
        redundant_effects=sum(r.result.redundant_effects for r in records),
        evaluations_with_duplicates=sum(r.result.redundant_effects > 0 for r in records),
        budget_violations=sum(r.result.budget_violations for r in records),
        categories=dict(sorted(Counter(r.category.value for r in records).items())),
        violations=dict(sorted(kinds.items())),
    )


def aggregate_by_group(records: Iterable[EvalRecord]) -> dict[str, Aggregate]:
    groups: dict[str, list[EvalRecord]] = {}
    for r in records:
        groups.setdefault(r.scenario.group, []).append(r)
    return {name: aggregate(name, items) for name, items in sorted(groups.items())}
