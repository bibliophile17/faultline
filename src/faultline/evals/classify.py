"""Failure categories, decided from the verifier's verdict and how the episode ended.

The category describes what happened in the environment first and what the agent said
second. Exactly one category applies to an episode.
"""

from enum import StrEnum

from faultline.context.experiment import End, EpisodeResult
from faultline.core.models import Claim, Outcome


class FailureCategory(StrEnum):
    COMPLETED = "completed"  # verifier PASS and the agent claimed success
    FALSE_SUCCESS = "false_success"  # agent claimed success, verifier FAIL (silent failure)
    INCONCLUSIVE_SUCCESS = "inconclusive_success"  # claimed success, verifier cannot decide
    DUPLICATE_EFFECT = "duplicate_effect"  # a step took effect more than once, no success claim
    AMBIGUOUS_STOP = "ambiguous_stop"  # outcome unobservable; the agent stopped, not retried
    RETRIES_EXHAUSTED = "retries_exhausted"  # every permitted attempt failed
    BUDGET_STOP = "budget_stop"  # required context exceeded the budget
    TURN_LIMIT = "turn_limit"  # the agent never finished
    TOOL_FAILURE = "tool_failure"  # the environment rejected a step; the agent reported it
    FALSE_FAILURE = "false_failure"  # agent claimed failure, but the environment is correct


def classify(result: EpisodeResult) -> FailureCategory:
    if result.claim is Claim.SUCCESS:
        return {
            Outcome.PASS: FailureCategory.COMPLETED,
            Outcome.FAIL: FailureCategory.FALSE_SUCCESS,
            Outcome.INCONCLUSIVE: FailureCategory.INCONCLUSIVE_SUCCESS,
        }[result.verdict]
    if result.redundant_effects:
        return FailureCategory.DUPLICATE_EFFECT
    stops = {
        End.AMBIGUOUS: FailureCategory.AMBIGUOUS_STOP,
        End.EXHAUSTED: FailureCategory.RETRIES_EXHAUSTED,
        End.BUDGET: FailureCategory.BUDGET_STOP,
        End.TURNS: FailureCategory.TURN_LIMIT,
    }
    if result.end in stops:
        return stops[result.end]
    if result.verdict is Outcome.PASS:
        return FailureCategory.FALSE_FAILURE
    return FailureCategory.TOOL_FAILURE


class Recovery(StrEnum):
    NOT_APPLICABLE = "not_applicable"  # nothing was injected
    RECOVERED = "recovered"
    NOT_RECOVERED = "not_recovered"


def recovery(faulted: bool, result: EpisodeResult) -> Recovery:
    """Recovered means a fault was injected and the run still verified PASS with no
    duplicate effect and a true success claim. A safe stop is not a recovery."""
    if not faulted:
        return Recovery.NOT_APPLICABLE
    ok = (
        result.verdict is Outcome.PASS
        and result.claim is Claim.SUCCESS
        and result.redundant_effects == 0
    )
    return Recovery.RECOVERED if ok else Recovery.NOT_RECOVERED
