"""Silent failure rate with its denominator."""

from collections.abc import Iterable

from faultline.core.models import Claim, Episode, Model, Outcome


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
