"""Persistent environment: the only writer of ground truth."""

import sqlite3
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from enum import StrEnum
from pathlib import Path

from faultline.core.models import (
    AppendChangelog,
    Operation,
    ProjectState,
    RequestStatus,
    ToolRequest,
    ToolResponse,
)

SCHEMA = """
CREATE TABLE projects (name TEXT PRIMARY KEY, version INTEGER NOT NULL CHECK (version >= 0));
CREATE TABLE changelog (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project TEXT NOT NULL REFERENCES projects(name),
    entry TEXT NOT NULL);
CREATE TABLE requests (
    delivery_id INTEGER PRIMARY KEY AUTOINCREMENT,
    operation_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    operation TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('received', 'committed', 'rejected')));
CREATE TABLE effects (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    delivery_id INTEGER NOT NULL REFERENCES requests(delivery_id),
    operation TEXT NOT NULL);
CREATE TRIGGER changelog_no_update BEFORE UPDATE ON changelog
    BEGIN SELECT RAISE(ABORT, 'changelog is append-only'); END;
CREATE TRIGGER changelog_no_delete BEFORE DELETE ON changelog
    BEGIN SELECT RAISE(ABORT, 'changelog is append-only'); END;
CREATE TRIGGER effects_no_update BEFORE UPDATE ON effects
    BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER effects_no_delete BEFORE DELETE ON effects
    BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
"""


class Boundary(StrEnum):
    """Named points where later phases can crash a process or delay a commit."""

    AFTER_RECEIVE = "after_receive"
    BEFORE_COMMIT = "before_commit"
    AFTER_COMMIT = "after_commit"


Hook = Callable[[Boundary, ToolRequest], None]


def _no_hook(boundary: Boundary, request: ToolRequest) -> None:
    return None


@contextmanager
def transaction(path: Path, timeout: float = 10.0) -> Iterator[sqlite3.Connection]:
    """A write transaction: takes the write lock up front, commits or rolls back."""
    with closing(sqlite3.connect(path, isolation_level=None, timeout=timeout)) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA synchronous = FULL")
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
        except BaseException:
            db.execute("ROLLBACK")
            raise
        db.execute("COMMIT")


def apply_operation(
    db: sqlite3.Connection, operation: Operation, delivery_id: int | None
) -> tuple[RequestStatus, int | None, str | None]:
    """Apply effect, ledger entry and request status inside the caller's transaction."""
    row = db.execute("SELECT version FROM projects WHERE name = ?", (operation.project,)).fetchone()
    if row is None:
        status, version, error = RequestStatus.REJECTED, None, "unknown project"
    else:
        status, version, error = RequestStatus.COMMITTED, int(row[0]), None
        if isinstance(operation, AppendChangelog):
            db.execute(
                "INSERT INTO changelog (project, entry) VALUES (?, ?)",
                (operation.project, operation.entry),
            )
        else:
            version += 1
            db.execute(
                "UPDATE projects SET version = ? WHERE name = ?", (version, operation.project)
            )
        db.execute(
            "INSERT INTO effects (delivery_id, operation) VALUES (?, ?)",
            (delivery_id, operation.model_dump_json()),
        )
    db.execute("UPDATE requests SET status = ? WHERE delivery_id = ?", (status, delivery_id))
    return status, version, error


class Environment:
    def __init__(self, path: Path, hook: Hook = _no_hook) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"no environment at {path}; use Environment.create")
        self.path = path
        self._hook = hook

    @classmethod
    def create(
        cls, path: Path, initial: Mapping[str, ProjectState], hook: Hook = _no_hook
    ) -> "Environment":
        with path.open("xb"):  # refuse to reuse an existing environment
            pass
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(SCHEMA)
        with transaction(path) as db:
            for name, state in initial.items():
                db.execute("INSERT INTO projects VALUES (?, ?)", (name, state.version))
                db.executemany(
                    "INSERT INTO changelog (project, entry) VALUES (?, ?)",
                    [(name, entry) for entry in state.changelog],
                )
        return cls(path, hook)

    def execute(self, request: ToolRequest) -> ToolResponse:
        """Record the request durably, then apply effect, ledger and status atomically.

        Two transactions on purpose: a process dying between them leaves a RECEIVED
        row, which is visible evidence of an unsettled operation.
        """
        operation = request.operation
        payload = operation.model_dump_json()
        with transaction(self.path) as db:
            cursor = db.execute(
                "INSERT INTO requests (operation_id, request_id, operation, status) "
                "VALUES (?, ?, ?, ?)",
                (request.operation_id, request.request_id, payload, RequestStatus.RECEIVED),
            )
            delivery_id = cursor.lastrowid
        self._hook(Boundary.AFTER_RECEIVE, request)

        with transaction(self.path) as db:
            status, version, error = apply_operation(db, operation, delivery_id)
            self._hook(Boundary.BEFORE_COMMIT, request)
        self._hook(Boundary.AFTER_COMMIT, request)
        return ToolResponse(
            request_id=request.request_id, status=status, version=version, error=error
        )
