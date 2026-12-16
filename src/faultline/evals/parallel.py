"""Run evaluations in parallel, each in its own process and its own directory.

Isolation
---------
Every job runs in `<batch>/<key>/` with its own job file, environment database, trace
database, record, stderr log and outputs. Keys are unique even when evaluation IDs are
identical (repeated trials). The parent is the only writer of the batch manifest. A job
that crashes, hangs, is killed or writes garbage cannot affect another job's files, and is
reported as an outcome with a non-`completed` status. It is never dropped and never
counted as a success.

Determinism
-----------
Jobs start in plan order (the semaphore is FIFO) and outcomes are returned in plan order,
so the batch digest does not depend on completion order or on the concurrency limit.
Timings live in `timing.json`, apart from the manifest.
"""

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Final

from faultline.core.models import Model
from faultline.evals.job import MEASURE_FILE, OUTCOME_FILE
from faultline.evals.measure import BatchTiming, Measurement
from faultline.evals.outcome import EvalOutcome, JobStatus, batch_digest
from faultline.evals.proc import kill_is_blocking, kill_tree, popen_kwargs
from faultline.evals.trials import EvalJob

__all__ = ["BatchRun", "EngineConfig", "run_batch", "run_jobs"]

MANIFEST: Final = "manifest.json"
TIMING: Final = "timing.json"


class EngineConfig(Model):
    concurrency: int = 2
    job_timeout: float = 120.0  # seconds, per evaluation process, including its workers

    def check(self) -> None:
        if self.concurrency < 1 or self.job_timeout <= 0:
            raise ValueError("concurrency and job_timeout must be positive")


class BatchRun(Model):
    outcomes: tuple[EvalOutcome, ...]  # plan order
    digest: str  # of the outcomes only
    timing: BatchTiming  # not part of the digest


def _failure(job: EvalJob, status: JobStatus, detail: str) -> EvalOutcome:
    task = (job.single or job.multi).task_id if (job.single or job.multi) else "probe"  # type: ignore[union-attr]
    return EvalOutcome(
        kind=job.kind,
        group=job.group,
        scenario_id=job.scenario_id,
        task_id=task,
        trial=job.trial,
        seed=job.seed,
        key=job.key,
        evaluation_id="",
        status=status,
        detail=detail,
    )


def _read(job: EvalJob, directory: Path) -> tuple[EvalOutcome, Measurement | None]:
    try:
        outcome = EvalOutcome.model_validate_json(
            (directory / OUTCOME_FILE).read_text(encoding="utf-8"), strict=False
        )
        if outcome.key != job.key:
            raise ValueError("outcome belongs to another job")
    except (OSError, ValueError):
        return _failure(job, JobStatus.INVALID_OUTPUT, "no readable outcome"), None
    try:
        measurement = Measurement.model_validate_json(
            (directory / MEASURE_FILE).read_text(encoding="utf-8"), strict=False
        )
    except (OSError, ValueError):
        measurement = None
    return outcome, measurement


class _Gauge:
    def __init__(self) -> None:
        self.running = 0
        self.peak = 0


async def _terminate(pid: int, *, propagate_cancel: bool) -> None:
    """Kill `pid`'s tree without stalling the event loop.

    Where killing waits on an external program (Windows `taskkill`) it runs in a worker
    thread. The kill is always allowed to finish: if this coroutine is cancelled meanwhile,
    the kill is still awaited, and the cancellation is re-raised afterwards only when
    `propagate_cancel` is set (the caller is not already in a cleanup path).
    """
    if not kill_is_blocking():
        kill_tree(pid)
        return
    task = asyncio.ensure_future(asyncio.to_thread(kill_tree, pid))
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                break
            cancelled = True
    if cancelled and propagate_cancel:
        raise asyncio.CancelledError


async def _drain_callbacks() -> None:
    """Let already-completed exit notifications reach their futures.

    A process exit takes several event-loop hops to resolve `process.wait()`, a timeout only
    one. If the loop was busy, the timeout can look earlier than an exit that had in fact
    already happened. A few zero-length yields settle that without extending the timeout.
    """
    for _ in range(5):
        await asyncio.sleep(0)


async def _run_one(
    job: EvalJob,
    batch: Path,
    config: EngineConfig,
    cancel: asyncio.Event | None,
    gauge: _Gauge,
) -> tuple[EvalOutcome, Measurement]:
    directory = batch / job.key
    directory.mkdir(parents=True)  # raises if the key was used: jobs never share a directory
    (directory / "job.json").write_text(
        job.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    gauge.running += 1
    gauge.peak = max(gauge.peak, gauge.running)
    started = time.perf_counter()
    process: asyncio.subprocess.Process | None = None
    stderr = (directory / "stderr.txt").open("wb")
    status = JobStatus.COMPLETED
    detail = ""
    futures: list[asyncio.Future[object]] = []
    terminated = False
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "faultline.evals.job",
            str(directory / "job.json"),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=stderr,
            **popen_kwargs(),
        )
        exited: asyncio.Future[object] = asyncio.ensure_future(process.wait())
        futures.append(exited)
        waiting: set[asyncio.Future[object]] = {exited}
        if cancel is not None:
            stop: asyncio.Future[object] = asyncio.ensure_future(cancel.wait())
            futures.append(stop)
            waiting.add(stop)
        done, _ = await asyncio.wait(
            waiting, timeout=config.job_timeout, return_when=asyncio.FIRST_COMPLETED
        )
        if exited not in done:
            await _drain_callbacks()
        if exited not in done and not exited.done():
            terminated = True
            await _terminate(process.pid, propagate_cancel=True)
            if cancel is not None and cancel.is_set():
                status, detail = JobStatus.CANCELLED, "cancelled while running"
            else:
                status, detail = JobStatus.TIMED_OUT, "killed after the job timeout"
        elif process.returncode != 0:
            status, detail = JobStatus.CRASHED, "evaluation process exited abnormally"
    except BaseException:  # includes cancellation of the whole batch
        if process is not None and not terminated:
            terminated = True
            await _terminate(process.pid, propagate_cancel=False)
        raise
    finally:
        for future in futures:
            future.cancel()
        stderr.close()
        gauge.running -= 1
        if process is not None:
            if process.returncode is None and not terminated:
                await _terminate(process.pid, propagate_cancel=False)
            # SIGKILL / taskkill /F end the process at once; wait so it is reaped and its
            # transport closed even when this coroutine is being cancelled.
            await asyncio.shield(process.wait())
    wall = time.perf_counter() - started
    if status is JobStatus.COMPLETED:
        outcome, measurement = _read(job, directory)
    else:
        outcome, measurement = _failure(job, status, detail), None
    base = measurement or Measurement(key=job.key, status=outcome.status)
    return outcome, base.model_copy(update={"status": outcome.status, "wall_seconds": wall})


async def run_jobs(
    jobs: tuple[EvalJob, ...],
    directory: Path,
    config: EngineConfig | None = None,
    cancel: asyncio.Event | None = None,
) -> BatchRun:
    """Run `jobs` with at most `config.concurrency` evaluation processes at once.

    Setting `cancel` stops new jobs from starting, kills running ones and marks both as
    cancelled. The batch directory may exist but must not contain any of the job keys.
    """
    config = config or EngineConfig()
    config.check()
    keys = [j.key for j in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError("job keys must be unique")
    directory.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(config.concurrency)
    gauge = _Gauge()
    started = time.perf_counter()

    async def guarded(job: EvalJob) -> tuple[EvalOutcome, Measurement]:
        async with semaphore:
            if cancel is not None and cancel.is_set():
                outcome = _failure(job, JobStatus.CANCELLED, "cancelled before it started")
                return outcome, Measurement(key=job.key, status=outcome.status)
            return await _run_one(job, directory, config, cancel, gauge)

    pending = [asyncio.ensure_future(guarded(j)) for j in jobs]
    try:
        results = await asyncio.gather(*pending)
    except BaseException as error:
        # Cancelled from outside, or a job raised: stop every job and wait until each has
        # killed and reaped its process before letting the error go on. `gather` has already
        # cancelled its children when it was itself cancelled; cancelling twice would
        # interrupt their cleanup.
        if not isinstance(error, asyncio.CancelledError):
            for task in pending:
                task.cancel()
        while True:
            try:
                await asyncio.gather(*pending, return_exceptions=True)
                break
            except asyncio.CancelledError:
                continue
        raise
    outcomes = tuple(o for o, _ in results)
    digest = batch_digest(outcomes)
    timing = BatchTiming(
        wall_seconds=time.perf_counter() - started,
        max_concurrency=gauge.peak,
        concurrency_limit=config.concurrency,
        measurements=tuple(m for _, m in results),
    )
    manifest = {"digest": digest, "outcomes": [o.model_dump(mode="json") for o in outcomes]}
    (directory / MANIFEST).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (directory / TIMING).write_text(
        timing.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return BatchRun(outcomes=outcomes, digest=digest, timing=timing)


def run_batch(
    jobs: tuple[EvalJob, ...], directory: Path, config: EngineConfig | None = None
) -> BatchRun:
    """Synchronous wrapper around `run_jobs`."""
    return asyncio.run(run_jobs(jobs, directory, config))
