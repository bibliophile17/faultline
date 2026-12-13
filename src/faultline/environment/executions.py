"""Persistent attempt records, claiming, commit and fencing.

Safety invariant for attempts made through this module: a new attempt is opened only
in the same transaction that observes no committed effect for the operation and
closes every earlier open attempt. A closed attempt cannot commit.
"""

import sqlite3
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

from pydantic import TypeAdapter

from faultline.core.models import Model, Operation, RequestStatus, ToolResponse, new_id
from faultline.environment.store import Boundary, apply_operation, transaction
from faultline.runtime.states import ALLOWED, OPEN_STATES, ExecutionState

_OPERATION: TypeAdapter[Operation] = TypeAdapter(Operation)

CrashHook = Callable[[Boundary], None]

SCHEMA = """
CREATE TABLE IF NOT EXISTS executions (
    attempt INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL UNIQUE,
    operation_id TEXT NOT NULL,
    operation TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN
        ('queued', 'running', 'committed', 'failed', 'interrupted')))
"""


class Action(StrEnum):
    START = "start"
    ALREADY_COMMITTED = "already_committed"
    ALREADY_FAILED = "already_failed"
    EXHAUSTED = "exhausted"
    AMBIGUOUS = "ambiguous"


class Decision(Model):
    action: Action
    request_id: str | None = None


class Execution(Model):
    request_id: str
    operation_id: str
    state: ExecutionState


class OperationConflict(ValueError):
    """One operation_id was used for two different operations."""


def _move(db: sqlite3.Connection, request_id: str, old: str, new: ExecutionState) -> None:
    if new not in ALLOWED.get(ExecutionState(old), set()):
        raise ValueError(f"illegal transition {old} -> {new}")
    changed = db.execute(
        "UPDATE executions SET state = ? WHERE request_id = ? AND state = ?",
        (new, request_id, old),
    ).rowcount
    if changed != 1:
        raise RuntimeError(f"attempt {request_id} was not in state {old}")


def _fence(db: sqlite3.Connection, attempts: list[tuple[str, str]]) -> None:
    """Close open attempts so that they can never commit."""
    for request_id, state in attempts:
        if state in OPEN_STATES:
            _move(db, request_id, state, ExecutionState.INTERRUPTED)
            db.execute(
                "UPDATE requests SET status = ? WHERE request_id = ? AND status = ?",
                (RequestStatus.REJECTED, request_id, RequestStatus.RECEIVED),
            )


class ExecutionStore:
    def __init__(self, path: Path, busy_timeout: float = 10.0) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"no environment at {path}")
        self.path = path
        self.busy_timeout = busy_timeout

    def initialize(self) -> None:
        with transaction(self.path, self.busy_timeout) as db:
            db.execute(SCHEMA)

    def reconcile(self, operation_id: str, operation: Operation, max_attempts: int) -> Decision:
        """Observe, fence and reserve in one transaction."""
        with transaction(self.path, self.busy_timeout) as db:
            attempts = db.execute(
                "SELECT request_id, operation, state FROM executions WHERE operation_id = ?",
                (operation_id,),
            ).fetchall()
            requests = db.execute(
                "SELECT request_id, operation, status FROM requests WHERE operation_id = ?",
                (operation_id,),
            ).fetchall()
            for _, payload, _ in [*attempts, *requests]:
                if _OPERATION.validate_json(payload) != operation:
                    raise OperationConflict(operation_id)

            if any(status == RequestStatus.COMMITTED for _, _, status in requests):
                return Decision(action=Action.ALREADY_COMMITTED)
            known = {request_id for request_id, _, _ in attempts}
            # An in-flight request from outside this protocol cannot be fenced.
            if any(s == RequestStatus.RECEIVED and r not in known for r, _, s in requests):
                return Decision(action=Action.AMBIGUOUS)
            if any(state == ExecutionState.FAILED for _, _, state in attempts):
                return Decision(action=Action.ALREADY_FAILED)

            _fence(db, [(request_id, state) for request_id, _, state in attempts])
            if len(attempts) >= max_attempts:
                return Decision(action=Action.EXHAUSTED)
            request_id = new_id()
            db.execute(
                "INSERT INTO executions (request_id, operation_id, operation, state) "
                "VALUES (?, ?, ?, ?)",
                (request_id, operation_id, operation.model_dump_json(), ExecutionState.QUEUED),
            )
            return Decision(action=Action.START, request_id=request_id)

    def settle(self, operation_id: str, operation: Operation) -> ExecutionState:
        """Stop an operation: fence open attempts, then report what the environment shows."""
        with transaction(self.path, self.busy_timeout) as db:
            rows = db.execute(
                "SELECT request_id, state, operation FROM executions WHERE operation_id = ?",
                (operation_id,),
            ).fetchall()
            if any(_OPERATION.validate_json(payload) != operation for _, _, payload in rows):
                raise OperationConflict(operation_id)  # not ours to fence
            attempts = [(request_id, state) for request_id, state, _ in rows]
            _fence(db, attempts)
            statuses = {
                row[0]
                for row in db.execute(
                    "SELECT status FROM requests WHERE operation_id = ?", (operation_id,)
                )
            }
        if RequestStatus.COMMITTED in statuses:
            return ExecutionState.COMMITTED
        if RequestStatus.RECEIVED in statuses:  # written outside the protocol
            return ExecutionState.UNKNOWN
        if any(state == ExecutionState.FAILED for _, state in attempts):
            return ExecutionState.FAILED
        return ExecutionState.INTERRUPTED

    def claim(self, request_id: str) -> int | None:
        """QUEUED -> RUNNING and record the request. None means this attempt was fenced."""
        with transaction(self.path, self.busy_timeout) as db:
            row = db.execute(
                "SELECT operation_id, operation, state FROM executions WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None or row[2] != ExecutionState.QUEUED:
                return None
            _move(db, request_id, row[2], ExecutionState.RUNNING)
            return db.execute(
                "INSERT INTO requests (operation_id, request_id, operation, status) "
                "VALUES (?, ?, ?, ?)",
                (row[0], request_id, row[1], RequestStatus.RECEIVED),
            ).lastrowid

    def commit(self, request_id: str, delivery_id: int, hook: CrashHook) -> ToolResponse | None:
        """Apply the effect only if the attempt is still RUNNING under the write lock."""
        with transaction(self.path, self.busy_timeout) as db:
            row = db.execute(
                "SELECT operation, state FROM executions WHERE request_id = ?", (request_id,)
            ).fetchone()
            if row is None or row[1] != ExecutionState.RUNNING:
                return None
            status, version, error = apply_operation(
                db, _OPERATION.validate_json(row[0]), delivery_id
            )
            done = status is RequestStatus.COMMITTED
            _move(
                db, request_id, row[1], ExecutionState.COMMITTED if done else ExecutionState.FAILED
            )
            hook(Boundary.BEFORE_COMMIT)
        return ToolResponse(request_id=request_id, status=status, version=version, error=error)

    def history(self, operation_id: str) -> tuple[Execution, ...]:
        with transaction(self.path, self.busy_timeout) as db:
            rows = db.execute(
                "SELECT request_id, state FROM executions WHERE operation_id = ? ORDER BY attempt",
                (operation_id,),
            ).fetchall()
        return tuple(
            Execution(request_id=r, operation_id=operation_id, state=ExecutionState(s))
            for r, s in rows
        )
