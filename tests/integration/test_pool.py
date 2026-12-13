"""Async pool: ordering is forced with pause points, not sleeps."""

import asyncio
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from faultline.core.models import BumpVersion, Operation, ProjectState
from faultline.environment.executions import ExecutionStore, OperationConflict
from faultline.environment.store import Environment
from faultline.faults.process import Mode, Point, ProcessFault
from faultline.runtime.pool import JobHandle, PoolClosed, PoolFull, WorkerPool
from faultline.runtime.states import OPEN_STATES
from faultline.runtime.states import ExecutionState as S
from faultline.tracing.events import EventKind, read_events
from faultline.verification.snapshot import read_snapshot

NAMES = [f"p{i}" for i in range(6)]


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return Environment.create(tmp_path / "env.db", {n: ProjectState(version=0) for n in NAMES}).path


def bump(i: int) -> BumpVersion:
    return BumpVersion(project=NAMES[i])


def pause(tmp_path: Path, name: str, point: Point = Point.AFTER_RECEIVE) -> ProcessFault:
    return ProcessFault(point=point, mode=Mode.PAUSE, release=str(tmp_path / name))


def reached(fault: ProcessFault) -> bool:
    return Path(f"{fault.release}.reached").exists()


def release(fault: ProcessFault) -> None:
    assert fault.release
    Path(fault.release).touch()


async def until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(60):
        while not condition():
            await asyncio.sleep(0.01)


def assert_consistent(db: Path) -> None:
    """No open attempts, and at most one effect per project."""
    snapshot = read_snapshot(db)
    store = ExecutionStore(db)
    for i, name in enumerate(NAMES):
        assert snapshot.projects[name].version <= 1
        assert not [e for e in store.history(f"op{i}") if e.state in OPEN_STATES]


def test_concurrency_limit(db: Path, tmp_path: Path) -> None:
    faults = [pause(tmp_path, f"r{i}") for i in range(5)]

    async def main() -> None:
        async with WorkerPool(db, concurrency=2) as pool:
            jobs = [await pool.submit(f"op{i}", bump(i), [f]) for i, f in enumerate(faults)]
            await until(lambda: sum(map(reached, faults)) == 2)
            # Both consumers are held, so nothing else can have spawned.
            assert pool.active_workers == 2
            assert sum(map(reached, faults)) == 2
            for fault in faults:
                release(fault)
            results = [await j.result() for j in jobs]
            assert [r.state for r in results] == [S.COMMITTED] * 5
            assert pool.peak_workers == 2 and pool.active_workers == 0

    asyncio.run(main())
    assert_consistent(db)


def test_backpressure(db: Path, tmp_path: Path) -> None:
    held = pause(tmp_path, "held")

    async def main() -> None:
        async with WorkerPool(db, concurrency=1, queue_size=1) as pool:
            await pool.submit("op0", bump(0), [held])
            await until(lambda: reached(held))
            await pool.submit("op1", bump(1))
            with pytest.raises(PoolFull):
                await pool.submit("op2", bump(2), wait=False)
            blocked = asyncio.create_task(pool.submit("op3", bump(3)))
            done, _ = await asyncio.wait({blocked}, timeout=0.2)
            assert not done
            release(held)
            assert (await (await blocked).result()).state is S.COMMITTED

    asyncio.run(main())
    assert read_snapshot(db).projects["p2"].version == 0


def test_duplicate_submission_shares_one_job(db: Path, tmp_path: Path) -> None:
    held = pause(tmp_path, "held")

    async def main() -> None:
        async with WorkerPool(db) as pool:
            first = await pool.submit("op0", bump(0), [held])
            second = await pool.submit("op0", bump(0))
            assert first.job_id == second.job_id
            with pytest.raises(OperationConflict):
                await pool.submit("op0", bump(1))
            release(held)
            assert await first.result() == await second.result()

    asyncio.run(main())
    assert len(read_snapshot(db).effects) == 1


def test_cancel_queued_job_never_launches(db: Path, tmp_path: Path) -> None:
    held = pause(tmp_path, "held")

    async def main() -> None:
        async with WorkerPool(db, concurrency=1) as pool:
            await pool.submit("op0", bump(0), [held])
            await until(lambda: reached(held))
            queued = await pool.submit("op1", bump(1))
            assert queued.cancel()
            result = await queued.result()
            assert result.cancelled and result.attempts == 0 and result.state is S.INTERRUPTED
            release(held)

    asyncio.run(main())
    assert ExecutionStore(db).history("op1") == ()


@pytest.mark.parametrize(
    ("point", "mode", "state", "version"),
    [
        (Point.BEFORE_START, Mode.HANG, S.INTERRUPTED, 0),
        (Point.AFTER_RECEIVE, Mode.HANG, S.INTERRUPTED, 0),
        (Point.BEFORE_COMMIT, Mode.HANG, S.INTERRUPTED, 0),  # killed holding the write lock
        (Point.AFTER_COMMIT, Mode.HANG, S.COMMITTED, 1),  # cancellation lost the race
    ],
)
def test_cancel_running_job(
    db: Path, tmp_path: Path, point: Point, mode: Mode, state: S, version: int
) -> None:
    fault = ProcessFault(point=point, mode=mode, release=str(tmp_path / "hang"))

    async def main() -> None:
        async with WorkerPool(db) as pool:
            job = await pool.submit("op0", bump(0), [fault])
            await until(lambda: reached(fault))
            assert job.cancel()
            assert not job.cancel()  # a second request cannot interrupt the clean-up
            result = await job.result()
            assert result.cancelled and result.state is state
            assert result.unmeasured_workers == 1
            assert pool.active_workers == 0

    asyncio.run(main())
    assert read_snapshot(db).projects["p0"].version == version
    assert_consistent(db)


@pytest.mark.parametrize("ticks", [0, 1, 2, 5, 20])
def test_cancel_at_arbitrary_moments_keeps_invariants(db: Path, ticks: int) -> None:
    """Which side wins is timing dependent; the assertions hold either way."""

    async def main() -> None:
        async with WorkerPool(db) as pool:
            job = await pool.submit("op0", bump(0))
            for _ in range(ticks):
                await asyncio.sleep(0)
            job.cancel()
            result = await job.result()
            effects = len(read_snapshot(db).effects)
            assert (result.state is S.COMMITTED) == (effects == 1)

    asyncio.run(main())
    assert_consistent(db)


def test_cancel_while_process_is_being_spawned(
    db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = pause(tmp_path, "held")
    real = asyncio.create_subprocess_exec
    spawned: list[asyncio.subprocess.Process] = []

    async def main() -> None:
        gate = asyncio.Event()

        async def slow_spawn(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            spawned.append(await real(*args, **kwargs))
            await gate.wait()
            return spawned[-1]

        monkeypatch.setattr(asyncio, "create_subprocess_exec", slow_spawn)
        async with WorkerPool(db) as pool:
            job = await pool.submit("op0", bump(0), [held])
            await until(lambda: bool(spawned))
            job.cancel()
            gate.set()
            assert (await job.result()).cancelled
            assert spawned[0].returncode is not None

    asyncio.run(main())
    assert read_snapshot(db).effects == ()
    assert_consistent(db)


def test_cancelling_a_waiter_does_not_cancel_the_job(db: Path, tmp_path: Path) -> None:
    held = pause(tmp_path, "held")

    async def main() -> None:
        async with WorkerPool(db) as pool:
            job = await pool.submit("op0", bump(0), [held])
            waiter = asyncio.create_task(job.result())
            await until(lambda: reached(held))
            waiter.cancel()
            await asyncio.wait({waiter})
            release(held)
            result = await job.result()
            assert result.state is S.COMMITTED and not result.cancelled

    asyncio.run(main())


@pytest.mark.parametrize("point", list(Point))
def test_worker_crash_recovery(db: Path, point: Point) -> None:
    async def main() -> None:
        async with WorkerPool(db) as pool:
            job = await pool.submit("op0", bump(0), [ProcessFault(point=point)])
            result = await job.result()
            assert result.state is S.COMMITTED
            assert result.attempts == (1 if point is Point.AFTER_COMMIT else 2)
            assert result.unmeasured_workers == 1

    asyncio.run(main())
    assert read_snapshot(db).projects["p0"].version == 1
    assert_consistent(db)


def test_recovers_attempt_left_by_a_dead_parent(db: Path) -> None:
    store = ExecutionStore(db)
    store.initialize()
    old = store.reconcile("op0", bump(0), 3)
    assert old.request_id and store.claim(old.request_id)

    async def main() -> None:
        async with WorkerPool(db) as pool:
            assert (await (await pool.submit("op0", bump(0))).result()).state is S.COMMITTED

    asyncio.run(main())
    assert [e.state for e in store.history("op0")] == [S.INTERRUPTED, S.COMMITTED]


def test_attempt_timeout_is_retried(db: Path, tmp_path: Path) -> None:
    fault = ProcessFault(point=Point.AFTER_RECEIVE, mode=Mode.HANG, release=str(tmp_path / "h"))

    async def main() -> None:
        async with WorkerPool(db, attempt_timeout=8) as pool:
            result = await (await pool.submit("op0", bump(0), [fault])).result()
            assert reached(fault)
            assert (result.state, result.attempts, result.timed_out) == (S.COMMITTED, 2, False)

    asyncio.run(main())
    assert_consistent(db)


def test_job_deadline(db: Path, tmp_path: Path) -> None:
    fault = ProcessFault(point=Point.BEFORE_COMMIT, mode=Mode.HANG, release=str(tmp_path / "h"))

    async def main() -> None:
        async with WorkerPool(db, job_deadline=8) as pool:
            result = await (await pool.submit("op0", bump(0), [fault])).result()
            assert reached(fault)
            assert (result.state, result.timed_out, result.cancelled) == (
                S.INTERRUPTED,
                True,
                False,
            )
            assert pool.active_workers == 0

    asyncio.run(main())
    assert_consistent(db)


def test_spawn_failure_surfaces_and_pool_survives(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
        raise OSError("cannot spawn")

    async def main() -> None:
        async with WorkerPool(db, concurrency=1) as pool:
            with monkeypatch.context() as patch:
                patch.setattr(asyncio, "create_subprocess_exec", broken)
                with pytest.raises(OSError, match="cannot spawn"):
                    await (await pool.submit("op0", bump(0))).result()
            assert (await (await pool.submit("op1", bump(1))).result()).state is S.COMMITTED

    asyncio.run(main())
    assert_consistent(db)


def test_graceful_close_drains(db: Path) -> None:
    async def main() -> list[JobHandle]:
        async with WorkerPool(db, concurrency=2) as pool:
            jobs = [await pool.submit(f"op{i}", bump(i)) for i in range(4)]
        with pytest.raises(PoolClosed):
            await pool.submit("op5", bump(5))
        assert all(j.done() for j in jobs)
        assert [(await j.result()).state for j in jobs] == [S.COMMITTED] * 4
        return jobs

    asyncio.run(main())
    assert len(read_snapshot(db).effects) == 4


def test_close_with_grace_cancels_and_releases_blocked_submitters(db: Path, tmp_path: Path) -> None:
    held = pause(tmp_path, "never")

    async def main() -> None:
        async with WorkerPool(db, concurrency=1, queue_size=1) as pool:
            running = await pool.submit("op0", bump(0), [held])
            await until(lambda: reached(held))
            queued = await pool.submit("op1", bump(1))
            blocked = asyncio.create_task(pool.submit("op2", bump(2)))
            await asyncio.sleep(0)
            await pool.close(grace=0.1)
            with pytest.raises(PoolClosed):
                await blocked
            assert (await running.result()).cancelled
            assert (await queued.result()).cancelled
            assert pool.active_workers == 0

    asyncio.run(main())
    assert read_snapshot(db).effects == ()
    assert_consistent(db)


def test_events_and_measurements(db: Path) -> None:
    async def main() -> None:
        async with WorkerPool(db) as pool:
            result = await (
                await pool.submit("op0", bump(0), [ProcessFault(point=Point.AFTER_RECEIVE)])
            ).result()
            assert result.worker_cpu_ns > 0 and result.unmeasured_workers == 1
            assert result.run_ns > 0 and result.queue_wait_ns >= 0
        assert pool.dropped_events == 0

    asyncio.run(main())
    events = read_events(db)
    attempt = [EventKind.ATTEMPT_STARTED, EventKind.WORKER_SPAWNED, EventKind.WORKER_EXITED]
    assert [e.kind for e in events] == [
        EventKind.JOB_SUBMITTED,
        EventKind.JOB_STARTED,
        *attempt,
        *attempt,
        EventKind.JOB_FINISHED,
    ]
    assert [e.seq for e in events] == sorted(e.seq for e in events)
    assert events[2].data["fault"] == "after_receive:exit"
    assert events[4].data["cpu_ns"] is None
    assert events[-1].data["state"] == "committed"


def test_cancelling_a_queued_job_frees_its_slot(db: Path, tmp_path: Path) -> None:
    held = pause(tmp_path, "held")

    async def main() -> None:
        async with WorkerPool(db, concurrency=1, queue_size=1) as pool:
            await pool.submit("op0", bump(0), [held])
            await until(lambda: reached(held))
            queued = await pool.submit("op1", bump(1))
            blocked = asyncio.create_task(pool.submit("op2", bump(2)))
            await asyncio.sleep(0)
            queued.cancel()
            done, _ = await asyncio.wait({blocked}, timeout=5)
            release(held)
            assert done, "submitter was not woken"

    asyncio.run(main())


def test_cancel_during_deadline_cleanup_cannot_hide_the_outcome(
    db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fault = ProcessFault(point=Point.AFTER_COMMIT, mode=Mode.HANG, release=str(tmp_path / "h"))
    entered, proceed = threading.Event(), threading.Event()

    async def main() -> None:
        async with WorkerPool(db, job_deadline=8) as pool:
            real = pool.store.settle

            def slow(operation_id: str, operation: Operation) -> S:
                entered.set()
                assert proceed.wait(30)
                return real(operation_id, operation)

            monkeypatch.setattr(pool.store, "settle", slow)
            job = await pool.submit("op0", bump(0), [fault])
            await until(entered.is_set)
            accepted = job.cancel()
            proceed.set()
            result = await job.result()
            assert not accepted
            assert (result.state, result.timed_out) == (S.COMMITTED, True)

    asyncio.run(main())


def test_conflicting_job_does_not_disturb_the_original(db: Path) -> None:
    store = ExecutionStore(db)
    store.initialize()
    original = store.reconcile("op0", bump(0), 3)
    assert original.request_id

    async def main() -> None:
        async with WorkerPool(db) as pool:
            with pytest.raises(OperationConflict):
                await (await pool.submit("op0", bump(1))).result()

    asyncio.run(main())
    assert [e.state for e in store.history("op0")] == [S.QUEUED]
