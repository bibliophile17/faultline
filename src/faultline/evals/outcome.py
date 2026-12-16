"""A flat, deterministic summary of one evaluation, whatever kind of run produced it.

Everything here is reproducible. Latency and CPU time are not, so they live in `Measurement`
and are never part of an outcome, a record or a digest.
"""

import hashlib
import json
from enum import StrEnum

from faultline.agents.harness import MultiRecord
from faultline.core.models import Claim, Model, Outcome
from faultline.evals.classify import FailureCategory
from faultline.evals.runner import EvalRecord
from faultline.tracing.events import EventKind


class JobStatus(StrEnum):
    COMPLETED = "completed"  # the evaluation ran and produced a verified outcome
    TIMED_OUT = "timed_out"  # killed by the engine's per-job timeout
    CRASHED = "crashed"  # the evaluation process exited abnormally
    CANCELLED = "cancelled"  # cancelled before it finished, or before it started
    INVALID_OUTPUT = "invalid_output"  # exited normally but left no readable outcome


class EvalOutcome(Model):
    kind: str  # "single", "multi" or "probe"
    group: str
    scenario_id: str
    task_id: str
    trial: int
    seed: int
    key: str  # unique per job; names the job's private directory
    evaluation_id: str
    status: JobStatus
    detail: str = ""  # fixed phrases only, so outcomes stay reproducible
    claim: Claim | None = None
    verdict: Outcome | None = None
    category: str | None = None
    success: bool = False  # verifier PASS and a true success claim
    false_success: bool = False
    redundant_effects: int = 0
    retries_used: int = 0
    steps_done: int = 0
    trace_digest: str | None = None
    violations: tuple[str, ...] = ()
    record_ref: str | None = None

    @property
    def finished(self) -> bool:
        return self.status is JobStatus.COMPLETED

    @property
    def completed_in_environment(self) -> bool:
        return self.verdict is Outcome.PASS


def single_outcome(job_fields: dict[str, object], record: EvalRecord) -> EvalOutcome:
    r = record.result
    workers = [e.operation_id for e in record.trace if e.kind is EventKind.WORKER_EXITED]
    return EvalOutcome(
        **job_fields,  # type: ignore[arg-type]
        evaluation_id=record.evaluation_id,
        status=JobStatus.COMPLETED,
        claim=r.claim,
        verdict=r.verdict,
        category=record.category.value,
        success=record.category is FailureCategory.COMPLETED,
        false_success=r.false_success,
        redundant_effects=r.redundant_effects,
        retries_used=max(0, len(workers) - len(set(workers))),
        steps_done=r.steps_done,
        trace_digest=record.trace_digest,
        violations=r.violations,
        record_ref=f"{record.evaluation_id}/record.json",
    )


def multi_outcome(job_fields: dict[str, object], record: MultiRecord) -> EvalOutcome:
    r = record.result
    return EvalOutcome(
        **job_fields,  # type: ignore[arg-type]
        evaluation_id=record.evaluation_id,
        status=JobStatus.COMPLETED,
        claim=r.claim,
        verdict=r.verdict,
        category=record.category.value,
        success=record.category.value == FailureCategory.COMPLETED.value,
        false_success=r.false_success,
        redundant_effects=r.redundant_effects,
        retries_used=r.retries_used,
        steps_done=r.steps_done,
        trace_digest=record.trace_digest,
        violations=r.violations,
        record_ref=f"{record.evaluation_id}/record.json",
    )


def batch_digest(outcomes: tuple[EvalOutcome, ...]) -> str:
    body = json.dumps([o.model_dump(mode="json") for o in outcomes], sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:16]
