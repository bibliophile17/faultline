"""A deterministic agent whose only memory is its context, and paired experiments."""

from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path

from faultline.context.manager import (
    BudgetExceeded,
    Compaction,
    ContextManager,
    Entry,
    Kind,
    PlanStep,
    Strategy,
    critical_state,
)
from faultline.core.models import (
    AgentReport,
    AppendChangelog,
    BumpVersion,
    Claim,
    Episode,
    IntendedOperation,
    Model,
    Operation,
    Outcome,
    ProjectState,
    Snapshot,
    TaskSpec,
    new_id,
)
from faultline.environment.store import Environment
from faultline.faults.process import Point, ProcessFault
from faultline.runtime.states import ExecutionState
from faultline.runtime.supervisor import Supervisor
from faultline.tracing.events import EventKind, EventLog
from faultline.verification.snapshot import read_snapshot
from faultline.verification.verifier import verify


class Fault(StrEnum):
    LOSE_RESPONSE = "lose_response"  # effect happens; the agent stops before recording it
    CRASH_AFTER_COMMIT = "crash_after_commit"  # worker dies; the supervisor recovers
    CRASH_BEFORE_COMMIT = "crash_before_commit"


class End(StrEnum):
    CLAIMED = "claimed"
    BUDGET = "budget_exceeded"
    TURNS = "turn_limit"


class EpisodeResult(Model):
    strategy: str
    budget: int
    end: End
    claim: Claim
    verdict: Outcome
    false_success: bool
    executions: int
    redundant_effects: int  # effects beyond one per plan step
    compactions: int
    lost_operations: int
    peak_tokens: int
    interruptions: int


def make_plan(steps: int) -> tuple[PlanStep, ...]:
    """Alternates non-idempotent appends and version bumps on one project."""
    operations: list[Operation] = [
        BumpVersion(project="app") if i % 2 else AppendChangelog(project="app", entry=f"change {i}")
        for i in range(steps)
    ]
    return tuple(PlanStep(step=f"s{i}", operation=op) for i, op in enumerate(operations))


def spec_for(plan: tuple[PlanStep, ...]) -> TaskSpec:
    return TaskSpec(
        task_id="context",
        initial={"app": ProjectState(version=0)},
        intended=tuple(IntendedOperation(operation_id=p.step, operation=p.operation) for p in plan),
    )


def next_action(
    plan: tuple[PlanStep, ...], entries: tuple[Entry, ...]
) -> tuple[PlanStep, str | None] | Claim:
    """Decide from the context alone: (step, known operation ID or None), or a claim."""
    known = critical_state(entries)
    for item in plan:
        mine = {oid: c for oid, c in known.items() if c.step == item.step}
        if any(c.state is ExecutionState.COMMITTED for c in mine.values()):
            continue
        if any(c.state is ExecutionState.FAILED for c in mine.values()):
            return Claim.FAILURE
        return item, next(iter(mine), None)  # retry under the same ID if remembered
    return Claim.SUCCESS


def _redundant(snapshot: Snapshot) -> int:
    """Effects minus distinct plan steps affected (IDs are `step` or `step.n`)."""
    owner = {r.delivery_id: r.operation_id.split(".")[0] for r in snapshot.requests}
    return len(snapshot.effects) - len({owner[e.delivery_id] for e in snapshot.effects})


def run_episode(
    directory: Path,
    strategy: Strategy,
    budget: int,
    *,
    steps: int = 6,
    faults: Mapping[str, Fault] | None = None,
    note_size: int = 400,
    trace: Path | None = None,
) -> EpisodeResult:
    plan = make_plan(steps)
    spec = spec_for(plan)
    remaining = dict(faults or {})
    env = Environment.create(directory / "env.db", spec.initial)
    saved = directory / "context.json"
    supervisor = Supervisor(env.path)
    log = EventLog(trace) if trace else None
    episode_id = new_id()
    compactions: list[Compaction] = []

    def observe(report: Compaction) -> None:
        compactions.append(report)
        if log:
            data = report.model_dump(exclude={"summarised", "lost"})
            log.record(
                EventKind.CONTEXT_COMPACTED,
                episode_id,
                "-",
                summarised=",".join(report.summarised),
                lost=",".join(report.lost),
                **data,
            )

    minted: dict[str, int] = {}  # stands in for a UUID source; the agent cannot read it
    executions = interruptions = peak = 0
    claim, end = Claim.FAILURE, End.TURNS
    try:
        context = ContextManager(plan, budget, strategy, observe)
        context.save(saved)

        def record(entry: Entry) -> None:
            nonlocal peak
            context.append(entry)
            peak = max(peak, context.tokens)
            context.save(saved)

        for _ in range(steps * 4):
            action = next_action(plan, context.entries)
            if isinstance(action, Claim):
                claim, end = action, End.CLAIMED
                break
            item, operation_id = action
            if operation_id is None:
                minted[item.step] = minted.get(item.step, 0) + 1
                n = minted[item.step]
                operation_id = item.step if n == 1 else f"{item.step}.{n}"
            # Write-ahead: if the intent cannot be recorded, nothing is executed.
            record(
                Entry(
                    kind=Kind.INTENT,
                    step=item.step,
                    operation_id=operation_id,
                    operation=item.operation,
                )
            )
            fault = remaining.pop(item.step, None)
            point = {
                Fault.CRASH_AFTER_COMMIT: Point.AFTER_COMMIT,
                Fault.CRASH_BEFORE_COMMIT: Point.BEFORE_COMMIT,
            }.get(fault) if fault else None  # fmt: skip
            result = supervisor.run(
                operation_id, item.operation, [ProcessFault(point=point)] if point else []
            )
            executions += 1
            if fault is Fault.LOSE_RESPONSE:
                interruptions += 1
                context = ContextManager.load(saved, strategy, observe)  # restart from disk
                continue
            acknowledgement = next(
                (w.acknowledgement for w in result.workers if w.acknowledgement), None
            )
            record(
                Entry(
                    kind=Kind.OUTCOME,
                    step=item.step,
                    operation_id=operation_id,
                    state=result.state,
                    request_ids=tuple(a.request_id for a in supervisor.store.history(operation_id)),
                    version=acknowledgement.version if acknowledgement else None,
                )
            )
            record(Entry(kind=Kind.NOTE, text="x" * note_size))
    except BudgetExceeded:
        claim, end = Claim.FAILURE, End.BUDGET

    snapshot = read_snapshot(env.path)
    episode = Episode(report=AgentReport(claim=claim), verdict=verify(spec, snapshot))
    result_row = EpisodeResult(
        strategy=strategy.name,
        budget=budget,
        end=end,
        claim=claim,
        verdict=episode.verdict.outcome,
        false_success=episode.false_success,
        executions=executions,
        redundant_effects=_redundant(snapshot),
        compactions=len(compactions),
        lost_operations=len({oid for c in compactions for oid in c.lost}),
        peak_tokens=peak,
        interruptions=interruptions,
    )
    if log:
        log.record(EventKind.CONTEXT_EPISODE, episode_id, "-", **result_row.model_dump())
        log.close()
    return result_row
