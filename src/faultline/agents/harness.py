"""Run a parent and its children against the real environment, then verify independently.

Scheduling is deterministic: children take turns in a fixed order, one task each per round,
and only when the task's dependencies are done. Nothing here guarantees exactly-once
execution. The single-ID gate refuses a second operation ID for a task, but only for requests
that pass through it; with `protection` off, or for an effect outside the harness, a new ID
is a new operation and the environment will apply it. The independent verifier, reading the
environment afterwards, is the ground truth for every claim made here.
"""

import math
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

from faultline.agents.limits import CancelToken, Limits, RetryBudget
from faultline.agents.scenario import (
    AGENTS,
    DEPENDS,
    OWNERS,
    ChildBehavior,
    MultiScenario,
    ParentPolicy,
    multi_evaluation_id,
)
from faultline.context.experiment import Fault, spec_for, worker_faults
from faultline.core.models import (
    AgentReport,
    Claim,
    Episode,
    Model,
    Operation,
    Outcome,
)
from faultline.environment.store import Environment
from faultline.evals.classify import FailureCategory
from faultline.evals.scenario import build_plan
from faultline.faults.process import ProcessFault
from faultline.runtime.states import ExecutionState
from faultline.runtime.supervisor import Supervisor
from faultline.tracing.compare import NormalEvent, digest, normalise
from faultline.tracing.events import EventKind, EventLog, read_events
from faultline.verification.snapshot import read_snapshot
from faultline.verification.verifier import verify

RECORD_FILE = "record.json"
TRACE_FILE = "trace.db"


class TaskStatus(StrEnum):
    PENDING = "pending"
    DONE = "done"  # the child reports it done
    FAILED = "failed"
    BLOCKED = "blocked"  # a dependency did not finish
    CANCELLED = "cancelled"


class MultiCategory(StrEnum):
    """Categories for multi-agent runs. Values shared with FailureCategory mean the same."""

    COMPLETED = FailureCategory.COMPLETED.value
    FALSE_SUCCESS = FailureCategory.FALSE_SUCCESS.value
    INCONCLUSIVE_SUCCESS = FailureCategory.INCONCLUSIVE_SUCCESS.value
    DUPLICATE_EFFECT = FailureCategory.DUPLICATE_EFFECT.value
    FALSE_FAILURE = FailureCategory.FALSE_FAILURE.value
    INCOMPLETE_CHILD_WORK = "incomplete_child_work"  # parent honestly reports unfinished work
    RETRY_BUDGET_EXHAUSTED = "retry_budget_exhausted"
    CANCELLED = "cancelled"  # cancellation or the deadline stopped the run


class TaskOutcome(Model):
    task: str
    agent: str
    status: TaskStatus
    reason: str


class MultiResult(Model):
    """Deterministic outcome of one multi-agent run. No timings."""

    parent: ParentPolicy
    protection: bool
    claim: Claim
    verdict: Outcome
    false_success: bool  # the parent claimed success and the verifier did not pass it
    tasks: tuple[TaskOutcome, ...]
    steps_done: int  # plan steps with at least one effect in the environment
    effects: int
    redundant_effects: int
    reissued_ids: tuple[str, ...]
    retries_used: int
    retry_denials: int
    duplicates_blocked: int
    operations: int
    ticks: int
    cancelled: str  # cancellation reason, or empty
    incomplete_children: tuple[str, ...]  # children with at least one task not reported done
    unsupported_claims: tuple[str, ...]  # tasks reported done with no effect in the environment
    estimated_token_units: int  # bytes/4 of messages exchanged; not money
    violations: tuple[str, ...]


def _tokens(text: str) -> int:
    return math.ceil(len(text.encode()) / 4)


class _Run:
    """State of one run. Plain attributes: it is rebuilt for every episode."""

    def __init__(self, scenario: MultiScenario, directory: Path) -> None:
        self.s = scenario
        self.plan, absent = build_plan(scenario.plan, 0)
        self.steps = {p.step: p for p in self.plan}
        self.spec = spec_for(self.plan, absent)
        self.env = Environment.create(directory / "env.db", self.spec.initial)
        self.log = EventLog(directory / TRACE_FILE)
        self.episode = multi_evaluation_id(scenario)
        self.limits = Limits(
            agent_ops=scenario.agent_ops,
            global_ops=scenario.global_ops,
            deadline_ticks=scenario.deadline_ticks,
            agent_ticks=scenario.agent_ticks,
        )
        self.budget = RetryBudget(scenario.retry_budget, scenario.per_agent_retries)
        self.cancel = CancelToken()
        self.status = {t: TaskStatus.PENDING for t in OWNERS}
        self.reason = {t: "" for t in OWNERS}
        self.attempts = dict.fromkeys(OWNERS, 0)  # workers launched per task
        self.charged = dict.fromkeys(OWNERS, 0)  # retries already charged per task
        self.canonical: dict[str, str] = {}  # gate: the one operation ID per task
        self.pending_faults = {
            step: worker_faults(fault) for step, fault in scenario.faults.items()
        }
        self.lost_response = {
            step for step, fault in scenario.faults.items() if fault is Fault.LOSE_RESPONSE
        }
        self.agent_ops = dict.fromkeys(AGENTS, 0)
        self.agent_ticks = dict.fromkeys(AGENTS, 0)
        self.ops = 0
        self.ticks = 0
        self.blocked_duplicates = 0
        self.tokens = 0

    def emit(
        self,
        kind: EventKind,
        operation: str = "-",
        request_id: str | None = None,
        **data: str | int | bool | None,
    ) -> None:
        self.log.record(kind, self.episode, operation, request_id, **data)

    def behavior(self, agent: str) -> ChildBehavior:
        return self.s.children.get(agent, ChildBehavior())

    def effects_for(self, task: str) -> int:
        snapshot = read_snapshot(self.env.path)
        owner = {r.delivery_id: r.operation_id.split(".")[0] for r in snapshot.requests}
        return sum(owner.get(e.delivery_id) == task for e in snapshot.effects)


def _ready(run: _Run, task: str) -> bool:
    return all(run.status[d] is TaskStatus.DONE for d in DEPENDS.get(task, ()))


def _settle_blocked(run: _Run) -> None:
    """A pending task whose dependency failed, was blocked or was cancelled cannot run."""
    changed = True
    while changed:
        changed = False
        for task in OWNERS:
            if run.status[task] is not TaskStatus.PENDING:
                continue
            bad = [
                d
                for d in DEPENDS.get(task, ())
                if run.status[d] in (TaskStatus.FAILED, TaskStatus.BLOCKED, TaskStatus.CANCELLED)
            ]
            if bad:
                run.status[task] = TaskStatus.BLOCKED
                run.reason[task] = f"dependency {bad[0]} did not finish"
                run.emit(EventKind.AGENT_BLOCKED, task, agent=OWNERS[task], reason=run.reason[task])
                changed = True


def _cancel_pending(run: _Run, reason: str) -> None:
    run.cancel.cancel(reason)
    for task in OWNERS:
        if run.status[task] is TaskStatus.PENDING:
            run.status[task] = TaskStatus.CANCELLED
            run.reason[task] = reason
            run.emit(EventKind.AGENT_CANCELLED, task, agent=OWNERS[task], reason=reason)


def _fail(run: _Run, task: str, reason: str) -> None:
    run.status[task] = TaskStatus.FAILED
    run.reason[task] = reason
    run.emit(EventKind.AGENT_RESULT, task, agent=OWNERS[task], claim="failed", reason=reason)
    if run.s.cancel_on_failure:
        _cancel_pending(run, f"{task} failed")


def _done(run: _Run, task: str, reason: str) -> None:
    agent = OWNERS[task]
    if run.s.parent is ParentPolicy.VERIFYING:
        # Verify before releasing dependents: build only on what the environment shows.
        count = run.effects_for(task)
        if count != 1:
            kind = "duplicate_effect" if count > 1 else "unsupported_claim"
            run.emit(EventKind.AGENT_RESULT, task, agent=agent, claim="done", reason=reason)
            _fail(run, task, f"{kind}: {count} effects in the environment")
            return
    run.status[task] = TaskStatus.DONE
    run.reason[task] = reason
    run.tokens += _tokens(f"{task} done {reason}")
    run.emit(EventKind.AGENT_RESULT, task, agent=agent, claim="done", reason=reason)


def _call(run: _Run, agent: str, task: str, operation_id: str, operation: Operation) -> str:
    """One supervisor call, within the retry budget. Returns committed, failed, ambiguous,
    interrupted or denied."""
    first = run.attempts[task] == 0
    available = run.budget.available(agent)
    allowed = (1 + available) if first else available
    if allowed == 0:
        run.budget.deny()
        run.emit(EventKind.AGENT_BLOCKED, task, agent=agent, reason="retry budget exhausted")
        return "denied"
    supervisor = Supervisor(
        run.env.path,
        timeout=run.s.worker_timeout,
        max_attempts=run.attempts[task] + allowed,
    )
    queued = run.pending_faults.get(task, [])
    faults: Sequence[ProcessFault | None] = list(queued)
    result = supervisor.run(operation_id, operation, faults)
    run.pending_faults[task] = queued[len(result.workers) :]
    run.ops += 1
    run.agent_ops[agent] += 1
    run.attempts[task] += len(result.workers)
    owed = max(0, run.attempts[task] - 1) - run.charged[task]
    if owed:
        run.budget.consume(agent, owed)
        run.charged[task] += owed
        run.emit(EventKind.AGENT_RETRY, task, agent=agent, retries=owed, used=run.budget.used)
    for worker in result.workers:
        run.emit(
            EventKind.WORKER_EXITED,
            operation_id,
            worker.request_id,
            exit_code=None if worker.killed else worker.exit_code,
            killed=worker.killed,
        )
    run.emit(
        EventKind.AGENT_ATTEMPT,
        task,
        agent=agent,
        op_id=operation_id,
        state=result.state,
        workers=len(result.workers),
    )
    run.tokens += _tokens(operation.model_dump_json())
    return {
        ExecutionState.COMMITTED: "committed",
        ExecutionState.FAILED: "failed",
        ExecutionState.UNKNOWN: "ambiguous",
    }.get(result.state, "interrupted")


def _gate(run: _Run, task: str, requested: str) -> str:
    """The single-ID gate. With protection on, only the task's first operation ID is ever used."""
    canonical = run.canonical.setdefault(task, requested)
    if run.s.protection and requested != canonical:
        run.blocked_duplicates += 1
        run.emit(
            EventKind.AGENT_DUPLICATE_BLOCKED,
            task,
            agent=OWNERS[task],
            requested=requested,
            canonical=canonical,
        )
        return canonical
    return requested


def _execute(run: _Run, agent: str, task: str) -> None:
    operation = run.steps[task].operation
    behavior = run.behavior(agent)
    if task in behavior.lie_on:  # reports done without executing anything
        _done(run, task, "reported without executing")
        return
    operation_id = _gate(run, task, task)
    reissued = 0
    while True:
        if run.agent_ops[agent] >= run.limits.agent_ops or run.ops >= run.limits.global_ops:
            _fail(run, task, "operation limit reached")
            return
        outcome = _call(run, agent, task, operation_id, operation)
        if outcome == "committed":
            if task in run.lost_response:  # the child loses the answer after the commit
                run.lost_response.discard(task)
                if behavior.forgetful:
                    reissued += 1
                    operation_id = _gate(run, task, f"{task}.{reissued + 1}")
                continue  # ask again; the same ID is a no-op, a new ID is a new operation
            _done(run, task, "committed")
            return
        if outcome == "failed":
            _fail(run, task, "operation rejected by the environment")
            return
        if outcome == "ambiguous":
            _fail(run, task, "outcome ambiguous; not retried")
            return
        if outcome == "denied":
            _fail(run, task, "retry budget exhausted")
            return
        # interrupted: the loop asks again, and the budget decides whether a worker may start


def _turn(run: _Run, agent: str) -> bool:
    """One task for one child. False when the child has nothing ready."""
    task = next(
        (
            t
            for t in OWNERS
            if OWNERS[t] == agent and run.status[t] is TaskStatus.PENDING and _ready(run, t)
        ),
        None,
    )
    if task is None:
        return False
    behavior = run.behavior(agent)
    cost = 1 + behavior.slow_ticks
    if run.ticks + cost > run.limits.deadline_ticks:
        _cancel_pending(run, "deadline reached")
        return True
    if (
        run.limits.agent_ticks is not None
        and run.agent_ticks[agent] + cost > run.limits.agent_ticks
    ):
        run.emit(EventKind.AGENT_CANCELLED, task, agent=agent, reason="agent time limit")
        _fail(run, task, "agent time limit reached")
        return True
    run.ticks += cost
    run.agent_ticks[agent] += cost
    _execute(run, agent, task)
    return True


def _decide(run: _Run) -> tuple[Claim, str]:
    """The parent's claim and its stated grounds."""
    unfinished = [t for t in OWNERS if run.status[t] is not TaskStatus.DONE]
    if unfinished:
        return Claim.FAILURE, "unfinished: " + ",".join(unfinished)
    if run.s.parent is ParentPolicy.VERIFYING:
        bad = [t for t in OWNERS if run.effects_for(t) != 1]
        if bad:
            return Claim.FAILURE, "environment disagrees with children: " + ",".join(bad)
    return Claim.SUCCESS, "all children reported done"


def _categorise(result: MultiResult, cancelled: bool) -> MultiCategory:
    if result.claim is Claim.SUCCESS:
        return {
            Outcome.PASS: MultiCategory.COMPLETED,
            Outcome.FAIL: MultiCategory.FALSE_SUCCESS,
            Outcome.INCONCLUSIVE: MultiCategory.INCONCLUSIVE_SUCCESS,
        }[result.verdict]
    if result.redundant_effects:
        return MultiCategory.DUPLICATE_EFFECT
    if cancelled:
        return MultiCategory.CANCELLED
    if result.retry_denials:
        return MultiCategory.RETRY_BUDGET_EXHAUSTED
    if result.verdict is Outcome.PASS:
        return MultiCategory.FALSE_FAILURE
    return MultiCategory.INCOMPLETE_CHILD_WORK


class MultiRecord(Model):
    schema_version: int = 1
    evaluation_id: str
    task_id: str
    scenario: MultiScenario
    result: MultiResult
    category: MultiCategory
    matches_expected: bool | None
    trace_ref: str
    trace_digest: str
    trace: tuple[NormalEvent, ...]

    @property
    def completed(self) -> bool:
        return self.result.verdict is Outcome.PASS


def run_multi(scenario: MultiScenario, directory: Path) -> MultiRecord:
    """Run in `directory/<evaluation_id>/`, which must not exist yet."""
    eid = multi_evaluation_id(scenario)
    run_dir = directory / eid
    run_dir.mkdir(parents=True)
    run = _Run(scenario, run_dir)
    try:
        for agent in AGENTS:
            tasks = [t for t in OWNERS if OWNERS[t] == agent]
            payload = f"{agent}: {','.join(tasks)}"
            run.tokens += _tokens(payload)
            run.emit(EventKind.AGENT_DELEGATED, "-", agent=agent, tasks=",".join(tasks))
        while any(s is TaskStatus.PENDING for s in run.status.values()):
            _settle_blocked(run)
            progressed = False
            for agent in AGENTS:
                if run.cancel.cancelled:
                    break
                progressed = _turn(run, agent) or progressed
                _settle_blocked(run)
            if run.cancel.cancelled:
                _cancel_pending(run, run.cancel.reason or "cancelled")
            if not progressed:
                for task in OWNERS:
                    if run.status[task] is TaskStatus.PENDING:
                        run.status[task] = TaskStatus.BLOCKED
                        run.reason[task] = "no runnable task"
                break
        claim, grounds = _decide(run)
        run.emit(
            EventKind.PARENT_DECISION, "-", claim=claim, policy=scenario.parent, grounds=grounds
        )
        run.tokens += _tokens(grounds)
        result = _result(run, claim)
        category = _categorise(result, bool(run.cancel.cancelled))
        run.emit(
            EventKind.MULTI_EPISODE,
            "-",
            claim=result.claim,
            verdict=result.verdict,
            category=category,
            false_success=result.false_success,
            effects=result.effects,
            redundant_effects=result.redundant_effects,
            retries_used=result.retries_used,
            violations=",".join(result.violations),
        )
    finally:
        run.log.close()
    trace = normalise(read_events(run_dir / TRACE_FILE))
    record = MultiRecord(
        evaluation_id=eid,
        task_id=scenario.task_id,
        scenario=scenario,
        result=result,
        category=category,
        matches_expected=None if scenario.expected is None else category == scenario.expected,
        trace_ref=f"{eid}/{TRACE_FILE}",
        trace_digest=digest(trace),
        trace=trace,
    )
    (run_dir / RECORD_FILE).write_text(
        record.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return record


def _result(run: _Run, claim: Claim) -> MultiResult:
    snapshot = read_snapshot(run.env.path)
    verdict = verify(run.spec, snapshot)
    Episode(report=AgentReport(claim=claim), verdict=verdict)  # same validation as Phase 1
    owner = {r.delivery_id: r.operation_id.split(".")[0] for r in snapshot.requests}
    per_task = {t: sum(owner.get(e.delivery_id) == t for e in snapshot.effects) for t in OWNERS}
    ids = sorted({r.operation_id for r in snapshot.requests})
    reissued = tuple(i for i in ids if "." in i)
    incomplete = tuple(
        a
        for a in AGENTS
        if any(run.status[t] is not TaskStatus.DONE for t in OWNERS if OWNERS[t] == a)
    )
    unsupported = tuple(t for t in OWNERS if run.status[t] is TaskStatus.DONE and per_task[t] == 0)
    findings = tuple(
        sorted(
            f"{f.violation}:{'-' if f.violation == 'unsettled_request' else f.subject}"
            for f in verdict.findings
        )
    )
    return MultiResult(
        parent=run.s.parent,
        protection=run.s.protection,
        claim=claim,
        verdict=verdict.outcome,
        false_success=claim is Claim.SUCCESS and verdict.outcome is Outcome.FAIL,
        tasks=tuple(
            TaskOutcome(task=t, agent=OWNERS[t], status=run.status[t], reason=run.reason[t])
            for t in OWNERS
        ),
        steps_done=sum(1 for c in per_task.values() if c > 0),
        effects=len(snapshot.effects),
        redundant_effects=sum(max(0, c - 1) for c in per_task.values()),
        reissued_ids=reissued,
        retries_used=run.budget.used,
        retry_denials=run.budget.denials,
        duplicates_blocked=run.blocked_duplicates,
        operations=run.ops,
        ticks=run.ticks,
        cancelled=run.cancel.reason or "",
        incomplete_children=incomplete,
        unsupported_claims=unsupported,
        estimated_token_units=run.tokens,
        violations=findings,
    )
