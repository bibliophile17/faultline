"""Append-only diagnostic events. Recovery and verification never read them."""

import json
import logging
import sqlite3
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from enum import StrEnum
from pathlib import Path

from faultline.core.models import Model
from faultline.environment.store import transaction

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS events (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id TEXT NOT NULL,
        operation_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        request_id TEXT,
        wall_time_ns INTEGER NOT NULL,
        mono_ns INTEGER NOT NULL,
        data TEXT NOT NULL)""",
    """CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
        BEGIN SELECT RAISE(ABORT, 'events are append-only'); END""",
    """CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
        BEGIN SELECT RAISE(ABORT, 'events are append-only'); END""",
)

Value = str | int | bool | None
_log = logging.getLogger(__name__)


class EventKind(StrEnum):
    JOB_SUBMITTED = "job_submitted"
    JOB_STARTED = "job_started"
    ATTEMPT_STARTED = "attempt_started"
    WORKER_SPAWNED = "worker_spawned"
    WORKER_EXITED = "worker_exited"
    JOB_FINISHED = "job_finished"
    SANDBOX_STARTED = "sandbox_started"
    SANDBOX_FINISHED = "sandbox_finished"
    CONTEXT_COMPACTED = "context_compacted"
    CONTEXT_EPISODE = "context_episode"
    OPERATION_RESULT = "operation_result"  # what the supervisor concluded for one operation
    AGENT_DELEGATED = "agent_delegated"  # parent assigned tasks to a child
    AGENT_ATTEMPT = "agent_attempt"  # a child asked the supervisor to run an operation
    AGENT_RETRY = "agent_retry"  # retries charged to the shared budget
    AGENT_RESULT = "agent_result"  # what a child reported for a task
    AGENT_BLOCKED = "agent_blocked"  # a task cannot run: dependency failed, or retries denied
    AGENT_CANCELLED = "agent_cancelled"  # cancellation or deadline reached a task
    AGENT_DUPLICATE_BLOCKED = "agent_duplicate_blocked"  # the gate refused a second operation ID
    PARENT_DECISION = "parent_decision"  # the parent's final claim and its grounds
    MULTI_EPISODE = "multi_episode"  # the verified outcome of a multi-agent run


class Event(Model):
    seq: int
    job_id: str
    operation_id: str
    kind: EventKind
    request_id: str | None
    wall_time_ns: int
    mono_ns: int
    data: dict[str, Value]


class EventLog:
    """One writer thread, so rows are stored in the order record() was called.

    Writes are asynchronous: events not yet flushed are lost if the parent dies.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.dropped = 0
        with transaction(path) as db:
            for statement in SCHEMA:
                db.execute(statement)
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="faultline-events")

    def record(
        self,
        kind: EventKind,
        job_id: str,
        operation_id: str,
        request_id: str | None = None,
        **data: Value,
    ) -> None:
        row = (
            job_id,
            operation_id,
            kind,
            request_id,
            time.time_ns(),
            time.perf_counter_ns(),
            json.dumps(data, sort_keys=True),
        )
        self._writer.submit(self._write, row).add_done_callback(self._check)

    def _write(self, row: tuple[object, ...]) -> None:
        with transaction(self.path) as db:
            db.execute(
                "INSERT INTO events (job_id, operation_id, kind, request_id, "
                "wall_time_ns, mono_ns, data) VALUES (?, ?, ?, ?, ?, ?, ?)",
                row,
            )

    def _check(self, future: Future[None]) -> None:
        error = future.exception()
        if error is not None:  # visible, but must not change what execution reports
            self.dropped += 1
            _log.error("event dropped: %s", error)

    def close(self) -> None:
        self._writer.shutdown(wait=True)


def read_events(path: Path) -> tuple[Event, ...]:
    with closing(sqlite3.connect(path, timeout=10)) as db:
        rows = db.execute(
            "SELECT seq, job_id, operation_id, kind, request_id, wall_time_ns, mono_ns, data "
            "FROM events ORDER BY seq"
        ).fetchall()
    return tuple(
        Event(
            seq=s,
            job_id=j,
            operation_id=o,
            kind=EventKind(k),
            request_id=r,
            wall_time_ns=w,
            mono_ns=m,
            data=json.loads(d),
        )
        for s, j, o, k, r, w, m, d in rows
    )
