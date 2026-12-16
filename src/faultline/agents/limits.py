"""Shared limits for an agent hierarchy.

Time here is a logical tick count, not wall-clock time, so runs and traces are reproducible.
Cancellation is cooperative: it takes effect between operations, so at most one operation is
in flight when it is requested. Wall-clock timeouts are enforced one level down, by the
supervisor for workers and by the parallel engine for whole evaluations.
"""

from faultline.core.models import Model


class RetryBudget:
    """One pool of retries for the whole hierarchy, with an optional per-agent cap.

    A retry is a worker attempt beyond the first for an operation. The first attempt of an
    operation is free. The budget is enforced before a worker is launched, never afterwards.
    """

    def __init__(self, total: int, per_agent: int | None = None) -> None:
        if total < 0 or (per_agent is not None and per_agent < 0):
            raise ValueError("budgets cannot be negative")
        self.total = total
        self.per_agent = per_agent
        self.used = 0
        self.denials = 0
        self._by_agent: dict[str, int] = {}

    def used_by(self, agent: str) -> int:
        return self._by_agent.get(agent, 0)

    def available(self, agent: str) -> int:
        left = self.total - self.used
        if self.per_agent is not None:
            left = min(left, self.per_agent - self.used_by(agent))
        return max(0, left)

    def consume(self, agent: str, count: int) -> None:
        if count < 0 or count > self.available(agent):
            raise ValueError("retry budget exceeded")  # a harness bug, not a scenario outcome
        self.used += count
        self._by_agent[agent] = self.used_by(agent) + count

    def deny(self) -> None:
        self.denials += 1


class Limits(Model):
    agent_ops: int = 20  # supervisor calls one child may make
    global_ops: int = 100  # supervisor calls across the hierarchy
    deadline_ticks: int = 1000  # logical time for the whole run
    agent_ticks: int | None = None  # logical time one child may spend


class CancelToken:
    """Set once by the parent; every child checks it before each operation."""

    def __init__(self) -> None:
        self.reason: str | None = None

    @property
    def cancelled(self) -> bool:
        return self.reason is not None

    def cancel(self, reason: str) -> bool:
        """True if this call cancelled; later calls keep the first reason."""
        if self.reason is None:
            self.reason = reason
            return True
        return False
