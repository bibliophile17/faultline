"""Execution states of one attempt."""

from enum import StrEnum


class ExecutionState(StrEnum):
    QUEUED = "queued"  # reserved; no worker has claimed it
    RUNNING = "running"  # claimed; no effect committed yet
    COMMITTED = "committed"  # effect is in the environment
    FAILED = "failed"  # environment rejected it; no effect
    INTERRUPTED = "interrupted"  # fenced; no effect, and it can never commit
    UNKNOWN = "unknown"  # outcome cannot be determined; never stored on an attempt


OPEN_STATES = (ExecutionState.QUEUED, ExecutionState.RUNNING)

ALLOWED = {
    ExecutionState.QUEUED: {ExecutionState.RUNNING, ExecutionState.INTERRUPTED},
    ExecutionState.RUNNING: {
        ExecutionState.COMMITTED,
        ExecutionState.FAILED,
        ExecutionState.INTERRUPTED,
    },
}
