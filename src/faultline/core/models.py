"""Shared typed schemas. This module performs no I/O."""

from enum import StrEnum
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

Identifier = Annotated[str, Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")]


class Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class AppendChangelog(Model):
    kind: Literal["append_changelog"] = "append_changelog"
    project: Identifier
    entry: str = Field(min_length=1, max_length=2000)


class BumpVersion(Model):
    kind: Literal["bump_version"] = "bump_version"
    project: Identifier


Operation = Annotated[AppendChangelog | BumpVersion, Field(discriminator="kind")]


def new_id() -> str:
    return uuid4().hex


class ToolRequest(Model):
    """One delivery of one attempt at one logical operation.

    operation_id is stable across retries. request_id names an attempt.
    Phase 1 records both and deliberately deduplicates on neither.
    """

    operation_id: Identifier
    request_id: Identifier = Field(default_factory=new_id)
    operation: Operation


class RequestStatus(StrEnum):
    RECEIVED = "received"  # accepted, outcome not yet recorded (in flight or orphaned)
    COMMITTED = "committed"
    REJECTED = "rejected"


class ToolResponse(Model):
    """What the caller observes. It may be lost; the environment record is not."""

    request_id: Identifier
    status: RequestStatus
    version: int | None = None
    error: str | None = None


class ProjectState(Model):
    version: int = Field(ge=0)
    changelog: tuple[str, ...] = ()


class RequestRecord(Model):
    delivery_id: int
    operation_id: str
    request_id: str
    status: RequestStatus
    operation: Operation


class EffectRecord(Model):
    seq: int
    delivery_id: int
    operation: Operation


class Snapshot(Model):
    """Environment-observed truth, read in a single transaction."""

    projects: dict[str, ProjectState]
    requests: tuple[RequestRecord, ...]
    effects: tuple[EffectRecord, ...]


class IntendedOperation(Model):
    operation_id: Identifier
    operation: Operation


class TaskSpec(Model):
    """The oracle: starting state and the effects that must each happen exactly once.

    Held by the evaluator. Never give it to an agent.
    """

    task_id: Identifier
    initial: dict[Identifier, ProjectState]
    intended: tuple[IntendedOperation, ...]


class Claim(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"
    NONE = "none"


class AgentReport(Model):
    """Agent-reported state. It is an assertion, never evidence."""

    claim: Claim
    detail: str = ""


class Outcome(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


class Violation(StrEnum):
    UNKNOWN_PROJECT = "unknown_project"
    UNEXPECTED_PROJECT = "unexpected_project"
    WRONG_VERSION = "wrong_version"
    WRONG_CHANGELOG = "wrong_changelog"
    DUPLICATE_EFFECT = "duplicate_effect"
    MISSING_EFFECT = "missing_effect"
    UNINTENDED_EFFECT = "unintended_effect"
    LEDGER_STATE_MISMATCH = "ledger_state_mismatch"
    UNSETTLED_REQUEST = "unsettled_request"


class Finding(Model):
    violation: Violation
    subject: str
    message: str


class Verdict(Model):
    task_id: str
    outcome: Outcome
    findings: tuple[Finding, ...]


class Episode(Model):
    """Keeps the claim and the verdict side by side, never merged."""

    report: AgentReport
    verdict: Verdict

    @property
    def false_success(self) -> bool:
        return self.report.claim is Claim.SUCCESS and self.verdict.outcome is Outcome.FAIL
