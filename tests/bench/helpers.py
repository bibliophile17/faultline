"""Synthetic batches: statistics and gates are tested on constructed outcomes, not processes."""

from collections.abc import Sequence

from faultline.core.models import Claim, Outcome
from faultline.evals.benchmark import BenchSummary, summarize
from faultline.evals.measure import BatchTiming, Measurement
from faultline.evals.outcome import EvalOutcome, JobStatus, batch_digest
from faultline.evals.parallel import BatchRun


def outcome(
    group: str,
    scenario: str,
    trial: int,
    *,
    ok: bool = True,
    false: bool = False,
    dup: int = 0,
    status: JobStatus = JobStatus.COMPLETED,
    eid: str | None = None,
) -> EvalOutcome:
    finished = status is JobStatus.COMPLETED
    return EvalOutcome(
        kind="single",
        group=group,
        scenario_id=scenario,
        task_id="t",
        trial=trial,
        seed=trial,
        key=f"{scenario}.t{trial:03d}",
        evaluation_id=eid or f"ev-{scenario}",
        status=status,
        claim=(Claim.SUCCESS if (ok or false) else Claim.FAILURE) if finished else None,
        verdict=(Outcome.PASS if ok else Outcome.FAIL) if finished else None,
        category="completed" if ok else "false_success" if false else "tool_failure",
        success=ok and finished,
        false_success=false and finished,
        redundant_effects=dup,
    )


def run_of(
    outcomes: Sequence[EvalOutcome], walls: Sequence[float] | None = None, tokens: int = 100
) -> BatchRun:
    walls = walls or [1.0] * len(outcomes)
    measurements = tuple(
        Measurement(
            key=o.key,
            status=o.status,
            wall_seconds=w,
            cpu_seconds=0.1,
            estimated_token_units=tokens,
        )
        for o, w in zip(outcomes, walls, strict=True)
    )
    timing = BatchTiming(
        wall_seconds=1.0, max_concurrency=1, concurrency_limit=1, measurements=measurements
    )
    return BatchRun(outcomes=tuple(outcomes), digest=batch_digest(tuple(outcomes)), timing=timing)


def bench(
    group: str,
    successes: int,
    n: int,
    *,
    false: int = 0,
    walls: Sequence[float] | None = None,
    tokens: int = 100,
    tasks: int = 1,
) -> BenchSummary:
    items = [
        outcome(
            group,
            f"{group}-{i % tasks}",
            i // tasks,
            ok=i < successes,
            false=(successes <= i < successes + false),
        )
        for i in range(n)
    ]
    return summarize(run_of(items, walls, tokens))
