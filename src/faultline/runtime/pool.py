"""Bounded asyncio worker pool over the Phase 2 fencing protocol."""

import asyncio
import contextlib
import sqlite3
import time
from collections import deque
from collections.abc import Coroutine, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from faultline.core.models import Model, Operation, new_id
from faultline.environment.executions import Action, ExecutionStore, OperationConflict
from faultline.faults.process import ProcessFault
from faultline.runtime.states import ExecutionState
from faultline.runtime.supervisor import parse_output, worker_command
from faultline.tracing.events import EventKind, EventLog

_REAP_TIMEOUT = 30.0
_FINAL = {
    Action.ALREADY_COMMITTED: ExecutionState.COMMITTED,
    Action.ALREADY_FAILED: ExecutionState.FAILED,
    Action.EXHAUSTED: ExecutionState.INTERRUPTED,
    Action.AMBIGUOUS: ExecutionState.UNKNOWN,
}


class PoolClosed(RuntimeError):
    pass


class PoolFull(RuntimeError):
    pass


class JobResult(Model):
    job_id: str
    operation_id: str
    state: ExecutionState  # read from the environment
    cancelled: bool = False  # cancellation was applied; the effect may still exist
    timed_out: bool = False  # the job deadline passed
    attempts: int = 0  # workers spawned by this job
    queue_wait_ns: int = 0
    run_ns: int = 0
    worker_cpu_ns: int = 0  # sum over workers that reported it
    unmeasured_workers: int = 0  # crashed or killed: CPU time unknown, not zero


async def _finish[T](awaitable: Coroutine[Any, Any, T] | asyncio.Future[T]) -> T:
    """Wait for a step to complete even if cancelled, then re-raise the cancellation."""
    task = asyncio.ensure_future(awaitable)
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        if not task.cancelled():
            task.exception()  # retrieved; cancellation takes precedence
        raise asyncio.CancelledError
    return task.result()


class Job:
    def __init__(
        self, operation_id: str, operation: Operation, faults: Sequence[ProcessFault | None]
    ) -> None:
        self.job_id = new_id()
        self.operation_id = operation_id
        self.operation = operation
        self.faults = tuple(faults)
        self.submitted_ns = time.perf_counter_ns()
        self.started_ns: int | None = None
        self.attempts = 0
        self.cpu_ns = 0
        self.unmeasured = 0
        self.cancel_requested = False
        self.settling = False  # clean-up has begun and must not be interrupted
        self.task: asyncio.Task[JobResult] | None = None
        self.future: asyncio.Future[JobResult] = asyncio.get_running_loop().create_future()

    def result_for(
        self, state: ExecutionState, *, cancelled: bool = False, timed_out: bool = False
    ) -> JobResult:
        now = time.perf_counter_ns()
        started = self.started_ns or now
        return JobResult(
            job_id=self.job_id,
            operation_id=self.operation_id,
            state=state,
            cancelled=cancelled,
            timed_out=timed_out,
            attempts=self.attempts,
            queue_wait_ns=started - self.submitted_ns,
            run_ns=now - started,
            worker_cpu_ns=self.cpu_ns,
            unmeasured_workers=self.unmeasured,
        )


class JobHandle:
    def __init__(self, pool: "WorkerPool", job: Job) -> None:
        self._pool = pool
        self._job = job
        self.job_id = job.job_id

    async def result(self) -> JobResult:
        """Cancelling the caller that waits here does not cancel the job."""
        return await asyncio.shield(self._job.future)

    def cancel(self) -> bool:
        """Request cancellation once. False if already requested or finished."""
        return self._pool._cancel(self._job)

    def done(self) -> bool:
        return self._job.future.done()


class WorkerPool:
    def __init__(
        self,
        path: Path,
        *,
        concurrency: int = 4,
        queue_size: int = 16,
        attempt_timeout: float = 30.0,
        job_deadline: float | None = None,
        max_attempts: int = 3,
    ) -> None:
        if min(concurrency, queue_size, max_attempts) < 1 or attempt_timeout <= 0:
            raise ValueError("limits must be positive")
        if job_deadline is not None and job_deadline <= 0:
            raise ValueError("job_deadline must be positive")
        self.path = path
        self.concurrency = concurrency
        self.queue_size = queue_size
        self.attempt_timeout = attempt_timeout
        self.job_deadline = job_deadline
        self.max_attempts = max_attempts
        self.store = ExecutionStore(path)
        self.active_workers = 0
        self.peak_workers = 0
        self._queue: deque[Job] = deque()
        self._live: dict[str, Job] = {}  # operation_id -> unfinished job
        self._closed = False
        self._consumers: list[asyncio.Task[None]] = []
        self._events: EventLog | None = None

    @property
    def dropped_events(self) -> int:
        return self._events.dropped if self._events else 0

    async def __aenter__(self) -> Self:
        if self._consumers or self._closed:
            raise RuntimeError("a pool can be started once")
        self.store.initialize()
        self._events = EventLog(self.path)
        self._changed = asyncio.Event()
        self._consumers = [asyncio.create_task(self._consume()) for _ in range(self.concurrency)]
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close(cancel=exc_type is not None)

    async def submit(
        self,
        operation_id: str,
        operation: Operation,
        faults: Sequence[ProcessFault | None] = (),
        *,
        wait: bool = True,
    ) -> JobHandle:
        """Queue an operation. Blocks while the queue is full, or raises if wait=False."""
        if self._events is None:
            raise RuntimeError("use the pool as an async context manager")
        while True:  # no await between a check and the action that relies on it
            if self._closed:
                raise PoolClosed
            live = self._live.get(operation_id)
            if live is not None:
                if live.operation != operation:
                    raise OperationConflict(operation_id)
                return JobHandle(self, live)
            if len(self._queue) < self.queue_size:
                break
            if not wait:
                raise PoolFull
            await self._changed.wait()
        job = Job(operation_id, operation, faults)
        self._live[operation_id] = job
        self._queue.append(job)
        self._record(EventKind.JOB_SUBMITTED, job)
        self._signal()
        return JobHandle(self, job)

    def _signal(self) -> None:
        """Wake every waiter; each re-checks its own condition."""
        self._changed.set()
        self._changed = asyncio.Event()

    async def close(self, *, cancel: bool = False, grace: float | None = None) -> None:
        """Stop accepting work. Drain it, or cancel it now or after `grace` seconds."""
        if self._events is None:
            return
        self._closed = True
        self._signal()
        pending = [job.future for job in self._live.values()]
        if pending and not cancel:
            await asyncio.wait(pending, timeout=grace)
        for job in list(self._live.values()):
            self._cancel(job)
        await asyncio.gather(*self._consumers)
        await asyncio.to_thread(self._events.close)

    def _record(
        self, kind: EventKind, job: Job, request_id: str | None = None, **data: str | int | None
    ) -> None:
        assert self._events is not None
        self._events.record(kind, job.job_id, job.operation_id, request_id, **data)

    def _cancel(self, job: Job) -> bool:
        if job.cancel_requested or job.settling or job.future.done():
            return False
        job.cancel_requested = True
        if job.task is not None:
            job.task.cancel()
        else:  # still queued: it never launches anything
            self._queue.remove(job)
            self._signal()  # a slot is free
            self._resolve(job, job.result_for(ExecutionState.INTERRUPTED, cancelled=True))
        return True

    def _resolve(self, job: Job, outcome: JobResult | BaseException) -> None:
        del self._live[job.operation_id]
        if isinstance(outcome, JobResult):
            self._record(
                EventKind.JOB_FINISHED,
                job,
                state=outcome.state,
                cancelled=outcome.cancelled,
                timed_out=outcome.timed_out,
                run_ns=outcome.run_ns,
            )
            job.future.set_result(outcome)
        else:
            self._record(EventKind.JOB_FINISHED, job, error=type(outcome).__name__)
            job.future.set_exception(outcome)

    async def _consume(self) -> None:
        while True:
            while not self._queue:
                if self._closed:
                    return
                await self._changed.wait()
            job = self._queue.popleft()
            job.started_ns = time.perf_counter_ns()
            job.task = asyncio.create_task(self._run(job))
            self._signal()  # a queue slot is free
            await asyncio.wait({job.task})
            if job.task.cancelled():  # cancelled before its first step
                self._resolve(job, job.result_for(ExecutionState.INTERRUPTED, cancelled=True))
            elif (error := job.task.exception()) is not None:
                self._resolve(job, error)
            else:
                self._resolve(job, job.task.result())

    async def _settle(self, job: Job) -> ExecutionState:
        job.settling = True
        try:
            return await _finish(
                asyncio.to_thread(self.store.settle, job.operation_id, job.operation)
            )
        except (sqlite3.OperationalError, OperationConflict):
            return ExecutionState.UNKNOWN

    async def _run(self, job: Job) -> JobResult:
        self._record(EventKind.JOB_STARTED, job)
        deadline = asyncio.timeout(self.job_deadline)
        try:
            async with deadline:
                return job.result_for(await self._drive(job))
        except asyncio.CancelledError:
            # This task belongs to this job alone, so cancellation ends here.
            return job.result_for(await self._settle(job), cancelled=True)
        except Exception as error:
            if isinstance(error, TimeoutError) and deadline.expired():
                return job.result_for(await self._settle(job), timed_out=True)
            await self._settle(job)  # leave no open attempt behind
            raise

    async def _drive(self, job: Job) -> ExecutionState:
        while True:
            try:
                decision = await _finish(
                    asyncio.to_thread(
                        self.store.reconcile,
                        job.operation_id,
                        job.operation,
                        self.max_attempts,
                    )
                )
            except sqlite3.OperationalError:
                return ExecutionState.UNKNOWN
            if decision.request_id is None:
                return _FINAL[decision.action]
            fault = job.faults[job.attempts] if job.attempts < len(job.faults) else None
            await self._attempt(job, decision.request_id, fault)

    async def _attempt(self, job: Job, request_id: str, fault: ProcessFault | None) -> None:
        """Run one worker to completion. On any exit path the process is reaped."""
        self._record(
            EventKind.ATTEMPT_STARTED,
            job,
            request_id,
            fault=None if fault is None else f"{fault.point}:{fault.mode}",
        )
        started = time.perf_counter_ns()
        spawn = asyncio.ensure_future(
            asyncio.create_subprocess_exec(
                *worker_command(self.path, request_id, fault), stdout=asyncio.subprocess.PIPE
            )
        )
        try:
            process = await _finish(spawn)
        except asyncio.CancelledError:
            if not spawn.cancelled() and spawn.exception() is None:
                orphan = spawn.result()
                self._kill(orphan)
                await _finish(asyncio.wait_for(orphan.communicate(), _REAP_TIMEOUT))
            raise
        job.attempts += 1
        self.active_workers += 1
        self.peak_workers = max(self.peak_workers, self.active_workers)
        self._record(EventKind.WORKER_SPAWNED, job, request_id, pid=process.pid)
        io = asyncio.ensure_future(process.communicate())
        killed = False
        cpu_ns: int | None = None
        try:
            done, _ = await asyncio.wait({io}, timeout=self.attempt_timeout)
            killed = not done
        finally:
            if not io.done():
                killed = True
                self._kill(process)
            try:
                output, _ = await _finish(asyncio.wait_for(io, _REAP_TIMEOUT))
                _, cpu_ns = parse_output(output.decode(errors="replace"))
            finally:
                self.active_workers -= 1
                if cpu_ns is None:
                    job.unmeasured += 1
                else:
                    job.cpu_ns += cpu_ns
                self._record(
                    EventKind.WORKER_EXITED,
                    job,
                    request_id,
                    exit_code=process.returncode,
                    killed=killed,
                    duration_ns=time.perf_counter_ns() - started,
                    cpu_ns=cpu_ns,
                )

    @staticmethod
    def _kill(process: asyncio.subprocess.Process) -> None:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):  # exited after the check
                process.kill()
