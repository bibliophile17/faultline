"""Real worker processes, real crashes and kills."""

import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

from faultline.core.models import (
    AppendChangelog,
    BumpVersion,
    IntendedOperation,
    Outcome,
    ProjectState,
    TaskSpec,
    Violation,
)
from faultline.environment.executions import Action, ExecutionStore, OperationConflict
from faultline.environment.store import Environment
from faultline.faults.process import CRASH_EXIT_CODE, Mode, Point, ProcessFault
from faultline.runtime.states import ExecutionState as S
from faultline.runtime.supervisor import OperationResult, Supervisor
from faultline.runtime.worker import FENCED_EXIT_CODE
from faultline.verification.snapshot import read_snapshot
from faultline.verification.verifier import verify

BUMP = BumpVersion(project="app")
SPEC = TaskSpec(
    task_id="bump",
    initial={"app": ProjectState(version=1)},
    intended=(IntendedOperation(operation_id="op", operation=BUMP),),
)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return Environment.create(tmp_path / "env.db", SPEC.initial).path


def states(db: Path) -> list[S]:
    return [e.state for e in ExecutionStore(db).history("op")]


def assert_applied_once(db: Path) -> None:
    snapshot = read_snapshot(db)
    assert len(snapshot.effects) == 1
    assert snapshot.projects["app"].version == 2
    assert verify(SPEC, snapshot).outcome is Outcome.PASS


def test_no_fault(db: Path) -> None:
    result = Supervisor(db).run("op", BUMP)
    assert result.state is S.COMMITTED
    assert result.workers[0].acknowledgement is not None
    assert states(db) == [S.COMMITTED]
    assert_applied_once(db)


@pytest.mark.parametrize("point", [Point.BEFORE_START, Point.AFTER_RECEIVE, Point.BEFORE_COMMIT])
def test_crash_before_commit_is_retried(db: Path, point: Point) -> None:
    result = Supervisor(db).run("op", BUMP, [ProcessFault(point=point)])
    assert result.state is S.COMMITTED
    assert [w.exit_code for w in result.workers] == [CRASH_EXIT_CODE, 0]
    assert states(db) == [S.INTERRUPTED, S.COMMITTED]
    assert_applied_once(db)


def test_crash_after_commit_is_not_retried(db: Path) -> None:
    result = Supervisor(db).run("op", BUMP, [ProcessFault(point=Point.AFTER_COMMIT)])
    assert result.state is S.COMMITTED
    assert result.reason is Action.ALREADY_COMMITTED
    assert len(result.workers) == 1
    assert result.workers[0].acknowledgement is None
    assert_applied_once(db)


@pytest.mark.parametrize(
    ("point", "launches"),
    [(Point.AFTER_RECEIVE, 2), (Point.BEFORE_COMMIT, 2), (Point.AFTER_COMMIT, 1)],
)
def test_hung_worker_is_killed_then_recovered(
    db: Path, tmp_path: Path, point: Point, launches: int
) -> None:
    marker = tmp_path / "hang"
    fault = ProcessFault(point=point, mode=Mode.HANG, release=str(marker))
    result = Supervisor(db, timeout=8).run("op", BUMP, [fault])
    assert Path(f"{marker}.reached").exists(), "worker was killed before reaching the point"
    assert result.workers[0].killed
    assert result.state is S.COMMITTED
    assert len(result.workers) == launches
    assert_applied_once(db)


def test_fenced_worker_that_is_still_alive_cannot_commit(db: Path, tmp_path: Path) -> None:
    release = tmp_path / "release"
    store = ExecutionStore(db)
    store.initialize()
    first = store.reconcile("op", BUMP, 3)
    assert first.request_id is not None
    fault = ProcessFault(point=Point.AFTER_RECEIVE, mode=Mode.PAUSE, release=str(release))
    command = [sys.executable, "-m", "faultline.runtime.worker", str(db), first.request_id]
    with subprocess.Popen([*command, fault.model_dump_json()]) as orphan:
        try:
            deadline = time.monotonic() + 30
            while not Path(f"{release}.reached").exists():
                assert time.monotonic() < deadline and orphan.poll() is None
                time.sleep(0.02)
            # A restarted parent recovers while the old worker is still alive.
            assert Supervisor(db).run("op", BUMP).state is S.COMMITTED
            release.touch()
            assert orphan.wait(timeout=30) == FENCED_EXIT_CODE
        finally:
            orphan.kill()
    assert states(db) == [S.INTERRUPTED, S.COMMITTED]
    assert_applied_once(db)


def test_budget_and_ids_persist_across_supervisors(db: Path) -> None:
    crash = ProcessFault(point=Point.AFTER_RECEIVE)
    first = Supervisor(db, max_attempts=2).run("op", BUMP, [crash, crash])
    assert (first.state, first.reason) == (S.INTERRUPTED, Action.EXHAUSTED)
    again = Supervisor(db, max_attempts=2).run("op", BUMP)
    assert again.reason is Action.EXHAUSTED and again.workers == ()
    assert states(db) == [S.INTERRUPTED, S.INTERRUPTED]
    verdict = verify(SPEC, read_snapshot(db))
    assert verdict.outcome is Outcome.FAIL
    assert {f.violation for f in verdict.findings} == {
        Violation.WRONG_VERSION,
        Violation.MISSING_EFFECT,
    }


def test_repeated_run_launches_nothing(db: Path) -> None:
    Supervisor(db).run("op", BUMP)
    again = Supervisor(db).run("op", BUMP)
    assert again.workers == () and again.reason is Action.ALREADY_COMMITTED
    assert_applied_once(db)


def test_unfenceable_in_flight_request_is_not_retried(db: Path) -> None:
    """A Phase 1 style request left RECEIVED could still be executing somewhere."""
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute(
            "INSERT INTO requests (operation_id, request_id, operation, status) "
            "VALUES ('op', 'outside', ?, 'received')",
            (BUMP.model_dump_json(),),
        )
    result = Supervisor(db).run("op", BUMP)
    assert (result.state, result.reason) == (S.UNKNOWN, Action.AMBIGUOUS)
    assert result.workers == () and states(db) == []


def test_unobservable_environment_is_unknown_and_not_retried(db: Path) -> None:
    supervisor = Supervisor(db, busy_timeout=0.1)
    with closing(sqlite3.connect(db, isolation_level=None)) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        result = supervisor.run("op", BUMP)
        blocker.execute("ROLLBACK")
    assert result.state is S.UNKNOWN and result.workers == ()


def test_rejection_is_final(db: Path) -> None:
    operation = BumpVersion(project="nope")
    first = Supervisor(db).run("op", operation)
    again = Supervisor(db).run("op", operation)
    assert first.state is S.FAILED and len(first.workers) == 1
    assert again.state is S.FAILED and again.workers == ()


def test_operation_id_cannot_be_reused_for_another_operation(db: Path) -> None:
    Supervisor(db).run("op", BUMP)
    with pytest.raises(OperationConflict):
        Supervisor(db).run("op", AppendChangelog(project="app", entry="x"))


def test_racing_supervisors_never_apply_twice(db: Path) -> None:
    results: list[OperationResult] = []

    def go() -> None:
        results.append(Supervisor(db, max_attempts=8).run("op", BUMP))

    threads = [threading.Thread(target=go) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert len(results) == 3
    assert len(read_snapshot(db).effects) <= 1
    assert states(db).count(S.COMMITTED) == len(read_snapshot(db).effects)


BLIND = """
import os, sys
from pathlib import Path
from faultline.core.models import BumpVersion, ToolRequest
from faultline.environment.store import Environment

def die(boundary, request):
    if boundary == "after_commit" and sys.argv[2] == "crash":
        os._exit(23)

env = Environment(Path(sys.argv[1]), hook=die)
env.execute(ToolRequest(operation_id="op", operation=BumpVersion(project="app")))
"""


def test_blind_retry_control_duplicates_and_is_detected(db: Path) -> None:
    """Same crash, but retried without looking: the verifier must catch it."""
    for mode, code in (("crash", CRASH_EXIT_CODE), ("ok", 0)):
        done = subprocess.run([sys.executable, "-c", BLIND, str(db), mode], timeout=60, check=False)
        assert done.returncode == code
    verdict = verify(SPEC, read_snapshot(db))
    assert verdict.outcome is Outcome.FAIL
    assert Violation.DUPLICATE_EFFECT in {f.violation for f in verdict.findings}
