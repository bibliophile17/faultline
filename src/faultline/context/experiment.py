"""A deterministic agent whose only memory is its context, and paired experiments."""

from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory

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
    Finding,
    IntendedOperation,
    Model,
    Operation,
    Outcome,
    ProjectState,
    RequestStatus,
    Snapshot,
    TaskSpec,
    Violation,
    new_id,
)
from faultline.environment.executions import Action
from faultline.environment.store import Environment, transaction
from faultline.faults.process import Mode, Point, ProcessFault
from faultline.runtime.states import ExecutionState
from faultline.runtime.supervisor import Supervisor
from faultline.tracing.events import EventKind, EventLog
from faultline.verification.snapshot import read_snapshot
from faultline.verification.verifier import verify

_MAX_ATTEMPTS = 3  # the supervisor default; EXHAUST_ATTEMPTS relies on it


class Fault(StrEnum):
    LOSE_RESPONSE = "lose_response"  # effect happens; the agent stops before recording it
    CRASH_AFTER_COMMIT = "crash_after_commit"  # worker dies; the supervisor recovers
    CRASH_BEFORE_COMMIT = "crash_before_commit"
    HANG_BEFORE_COMMIT = "hang_before_commit"  # worker stalls; the supervisor kills it on timeout
    EXHAUST_ATTEMPTS = "exhaust_attempts"  # every permitted attempt dies before it commits


class End(StrEnum):
    CLAIMED = "claimed"
    BUDGET = "budget_exceeded"
    TURNS = "turn_limit"
    AMBIGUOUS = "ambiguous"  # outcome cannot be established, so the agent stops, not retries
    EXHAUSTED = "attempts_exhausted"  # the supervisor will not start another attempt


class EpisodeResult(Model):
    strategy: str
    budget: int
    end: End
    claim: Claim
    verdict: Outcome
    false_success: bool
    executions: int
    redundant_effects: int  # effects beyond one per plan step
    reissued_ids: tuple[str, ...]  # operation IDs the agent minted for a step it had already run
    budget_violations: int  # times required state could not fit; 0 or 1, the episode stops
    compactions: int
    lost_operations: int
    peak_tokens: int
    interruptions: int
    effects: int = 0  # rows in the environment's effect ledger
    steps_done: int = 0  # plan steps with at least one effect
    violations: tuple[str, ...] = ()  # verifier findings as "violation:subject", sorted


def make_plan(steps: int) -> tuple[PlanStep, ...]:
    """Alternates non-idempotent appends and version bumps on one project."""
    operations: list[Operation] = [
        BumpVersion(project="app") if i % 2 else AppendChangelog(project="app", entry=f"change {i}")
        for i in range(steps)
    ]
    return tuple(PlanStep(step=f"s{i}", operation=op) for i, op in enumerate(operations))


def spec_for(plan: tuple[PlanStep, ...], absent: frozenset[str] = frozenset()) -> TaskSpec:
    """Oracle for a plan. `absent` projects are named by the plan but missing from the
    environment, so the tool rejects their operations and the oracle cannot be satisfied."""
    projects = {p.operation.project for p in plan} - absent
    return TaskSpec(
        task_id="context",
        initial={name: ProjectState(version=0) for name in sorted(projects)},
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


def _reissued(snapshot: Snapshot) -> tuple[str, ...]:
    """Operation IDs beyond the first for each step. Fencing is per ID, so these escape it."""
    seen: dict[str, str] = {}
    for r in snapshot.requests:
        seen.setdefault(r.operation_id, r.operation_id.split(".")[0])
    first = {step: step for step in seen.values()}
    return tuple(sorted(oid for oid in seen if oid not in first))


def _redundant(snapshot: Snapshot) -> int:
    """Effects minus distinct plan steps affected (IDs are `step` or `step.n`)."""
    owner = {r.delivery_id: r.operation_id.split(".")[0] for r in snapshot.requests}
    return len(snapshot.effects) - len({owner[e.delivery_id] for e in snapshot.effects})


def _steps_done(snapshot: Snapshot) -> int:
    owner = {r.delivery_id: r.operation_id.split(".")[0] for r in snapshot.requests}
    return len({owner[e.delivery_id] for e in snapshot.effects})


def _violations(findings: tuple[Finding, ...]) -> tuple[str, ...]:
    """Stable labels. An unsettled request is named by a random ID, so its subject is dropped."""
    return tuple(
        sorted(
            f"{f.violation}:{'-' if f.violation is Violation.UNSETTLED_REQUEST else f.subject}"
            for f in findings
        )
    )


def worker_faults(fault: Fault | None) -> list[ProcessFault]:
    """Faults for the workers of one supervisor call, in launch order."""
    if fault is Fault.CRASH_AFTER_COMMIT:
        return [ProcessFault(point=Point.AFTER_COMMIT)]
    if fault is Fault.CRASH_BEFORE_COMMIT:
        return [ProcessFault(point=Point.BEFORE_COMMIT)]
    if fault is Fault.HANG_BEFORE_COMMIT:
        return [ProcessFault(point=Point.BEFORE_COMMIT, mode=Mode.HANG)]
    if fault is Fault.EXHAUST_ATTEMPTS:
        return [ProcessFault(point=Point.BEFORE_COMMIT)] * _MAX_ATTEMPTS
    return []  # LOSE_RESPONSE acts on the agent, not on a worker


def run_episode(
    directory: Path,
    strategy: Strategy,
    budget: int,
    *,
    steps: int = 6,
    faults: Mapping[str, Fault] | None = None,
    note_size: int = 400,
    trace: Path | None = None,
    plan: tuple[PlanStep, ...] | None = None,
    absent: frozenset[str] = frozenset(),
    in_flight: tuple[str, ...] = (),
    worker_timeout: float = 30.0,
) -> EpisodeResult:
    """`plan` replaces the default alternating plan. `in_flight` names steps that already have
    an unsettled request written outside the supervisor's protocol (an ambiguous outcome)."""
    plan = plan if plan is not None else make_plan(steps)
    steps = len(plan)
    spec = spec_for(plan, absent)
    remaining = dict(faults or {})
    env = Environment.create(directory / "env.db", spec.initial)
    saved = directory / "context.json"
    supervisor = Supervisor(env.path, timeout=worker_timeout, max_attempts=_MAX_ATTEMPTS)
    for step in in_flight:
        operation = next(p.operation for p in plan if p.step == step)
        with transaction(env.path) as db:
            db.execute(
                "INSERT INTO requests (operation_id, request_id, operation, status) "
                "VALUES (?, ?, ?, ?)",
                (step, f"external-{step}", operation.model_dump_json(), RequestStatus.RECEIVED),
            )
    log = EventLog(trace) if trace else None
    episode_id = new_id()
    compactions: list[Compaction] = []

    def observe(report: Compaction) -> None:
        compactions.append(report)
        if log:
            data = report.model_dump(exclude={"summarised", "lost", "retained"})
            log.record(
                EventKind.CONTEXT_COMPACTED,
                episode_id,
                "-",
                summarised=",".join(report.summarised),
                lost=",".join(report.lost),
                retained=",".join(report.retained),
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
            result = supervisor.run(operation_id, item.operation, worker_faults(fault))
            executions += 1
            if log:
                for w in result.workers:
                    log.record(  # a killed worker's exit code differs by OS, so it is omitted
                        EventKind.WORKER_EXITED,
                        episode_id,
                        operation_id,
                        w.request_id,
                        exit_code=None if w.killed else w.exit_code,
                        killed=w.killed,
                    )
                log.record(
                    EventKind.OPERATION_RESULT,
                    episode_id,
                    operation_id,
                    state=result.state,
                    reason=result.reason,
                    workers=len(result.workers),
                )
            if result.state is ExecutionState.UNKNOWN:  # never retry what cannot be observed
                claim, end = Claim.FAILURE, End.AMBIGUOUS
                break
            if result.reason is Action.EXHAUSTED:
                claim, end = Claim.FAILURE, End.EXHAUSTED
                break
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
    verdict = verify(spec, snapshot)
    episode = Episode(report=AgentReport(claim=claim), verdict=verdict)
    result_row = EpisodeResult(
        strategy=strategy.name,
        budget=budget,
        end=end,
        claim=claim,
        verdict=episode.verdict.outcome,
        false_success=episode.false_success,
        executions=executions,
        redundant_effects=_redundant(snapshot),
        reissued_ids=_reissued(snapshot),
        budget_violations=int(end is End.BUDGET),
        compactions=len(compactions),
        lost_operations=len({oid for c in compactions for oid in c.lost}),
        peak_tokens=peak,
        interruptions=interruptions,
        effects=len(snapshot.effects),
        steps_done=_steps_done(snapshot),
        violations=_violations(verdict.findings),
    )
    if log:
        row = result_row.model_dump()
        row["reissued_ids"] = ",".join(result_row.reissued_ids)
        row["violations"] = ",".join(result_row.violations)
        log.record(EventKind.CONTEXT_EPISODE, episode_id, "-", **row)
        log.close()
    return result_row


Arm = tuple[Strategy, int]


def run_paired(
    arms: tuple[Arm, ...],
    *,
    steps: int = 6,
    faults: Mapping[str, Fault] | None = None,
    note_size: int = 400,
    trace: Path | None = None,
) -> tuple[EpisodeResult, ...]:
    """Identical plan, fault schedule and note sizes; only the strategy and budget differ."""
    results: list[EpisodeResult] = []
    for strategy, budget in arms:
        with TemporaryDirectory() as directory:
            results.append(
                run_episode(
                    Path(directory),
                    strategy,
                    budget,
                    steps=steps,
                    faults=faults,
                    note_size=note_size,
                    trace=trace,
                )
            )
    return tuple(results)


class FencingControl(Model):
    """The same committed operation run again under its own ID, then under a new one."""

    effects_after_same_id: int
    effects_after_new_id: int
    verdict: Outcome
    reissued_ids: tuple[str, ...]


def fencing_control(directory: Path) -> FencingControl:
    """Per-operation-ID fencing stops a retry of `s0` but cannot stop `s0.2`."""
    plan = make_plan(1)
    spec = spec_for(plan)
    env = Environment.create(directory / "env.db", spec.initial)
    supervisor = Supervisor(env.path)
    item = plan[0]
    supervisor.run("s0", item.operation)
    supervisor.run("s0", item.operation)  # same ID: recovery observes the commit, adds nothing
    same = len(read_snapshot(env.path).effects)
    supervisor.run("s0.2", item.operation)  # new ID: a different operation as far as fencing goes
    snapshot = read_snapshot(env.path)
    return FencingControl(
        effects_after_same_id=same,
        effects_after_new_id=len(snapshot.effects),
        verdict=verify(spec, snapshot).outcome,
        reissued_ids=_reissued(snapshot),
    )
