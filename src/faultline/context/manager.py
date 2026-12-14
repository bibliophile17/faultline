"""Budgeted context for a deterministic agent.

Token counts are an estimate: the UTF-8 length of an entry's JSON, divided by four and
rounded up. They are not any model's tokenizer, and budgets here say nothing about a
model's context window.

What may be compacted
---------------------
Critical state is kept per operation ID (see `Critical`): the step, the latest known
execution state, the request IDs, the acknowledged version, and, until the operation is
settled, the full operation needed to retry it. Compaction rules:

* A NOTE (verbose observation) may be dropped at any time.
* An operation that is COMMITTED or FAILED is settled. Its intent and outcome entries may
  be merged into one RECORD that keeps the step, state, request IDs and version. The
  operation payload may go, because a settled operation is never retried.
* An operation that is pending (no outcome yet), INTERRUPTED, UNKNOWN, QUEUED or RUNNING is
  unsettled. Its entries are never merged or dropped by a strategy that `preserves`.
* A RECORD is never dropped by `PinnedState`. If records alone exceed the budget, the
  manager raises `BudgetExceeded` instead of removing them.

`Truncate` ignores these rules on purpose, as a control. The manager reports what it lost.
"""

import hashlib
import math
import os
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from faultline.core.models import Identifier, Model, Operation
from faultline.runtime.states import ExecutionState


class BudgetExceeded(RuntimeError):
    """Required state does not fit. Nothing was dropped to make it fit."""


class InvariantViolation(RuntimeError):
    """A strategy that promises preservation changed critical state."""


class ContextCorrupted(RuntimeError):
    pass


class Kind(StrEnum):
    INTENT = "intent"  # about to execute; pending until an outcome exists
    OUTCOME = "outcome"  # tool result and recovery metadata
    RECORD = "record"  # compact form of a settled intent plus its outcome
    NOTE = "note"  # verbose, non-critical observation


class Entry(Model):
    kind: Kind
    step: Identifier | None = None
    operation_id: str | None = None
    operation: Operation | None = None
    state: ExecutionState | None = None
    request_ids: tuple[str, ...] = ()
    version: int | None = None
    text: str | None = None


class PlanStep(Model):
    step: Identifier
    operation: Operation


class Critical(Model):
    """What must survive compaction, per operation ID."""

    step: str
    state: ExecutionState | None  # None means pending
    request_ids: tuple[str, ...]
    version: int | None
    operation: Operation | None  # required while the operation may need to be retried


SETTLED = (ExecutionState.COMMITTED, ExecutionState.FAILED)


def estimate_tokens(model: Model) -> int:
    return math.ceil(len(model.model_dump_json(exclude_defaults=True).encode()) / 4)


def cost(plan: tuple[PlanStep, ...], entries: tuple[Entry, ...]) -> int:
    return sum(map(estimate_tokens, plan)) + sum(map(estimate_tokens, entries))


def critical_state(entries: tuple[Entry, ...]) -> dict[str, Critical]:
    state: dict[str, Critical] = {}
    for e in entries:
        if e.kind is Kind.NOTE:
            continue
        assert e.operation_id and e.step
        old = state.get(e.operation_id)
        outcome = e.state if e.state is not None else (old.state if old else None)
        state[e.operation_id] = Critical(
            step=e.step,
            state=outcome,
            request_ids=e.request_ids or (old.request_ids if old else ()),
            version=e.version if e.version is not None else (old.version if old else None),
            operation=None
            if outcome in SETTLED
            else (e.operation or (old.operation if old else None)),
        )
    return state


class Strategy(Protocol):
    name: str
    preserves: bool

    def compact(
        self, plan: tuple[PlanStep, ...], entries: tuple[Entry, ...], budget: int
    ) -> tuple[Entry, ...]: ...


class FullHistory:
    name = "full"
    preserves = True

    def compact(
        self, plan: tuple[PlanStep, ...], entries: tuple[Entry, ...], budget: int
    ) -> tuple[Entry, ...]:
        return entries  # the manager raises if this does not fit


class PinnedState:
    """Drop old notes, then merge settled operations. Unsettled ones stay verbatim."""

    name = "pinned"
    preserves = True

    def compact(
        self, plan: tuple[PlanStep, ...], entries: tuple[Entry, ...], budget: int
    ) -> tuple[Entry, ...]:
        kept = list(entries)
        while cost(plan, tuple(kept)) > budget:
            note = next((i for i, e in enumerate(kept) if e.kind is Kind.NOTE), None)
            if note is None:
                break
            del kept[note]
        if cost(plan, tuple(kept)) <= budget:
            return tuple(kept)
        state = critical_state(tuple(kept))
        merged: list[Entry] = []
        done: set[str] = set()
        for e in kept:
            oid = e.operation_id
            if oid is None or state[oid].state not in SETTLED:
                merged.append(e)
            elif oid not in done:
                done.add(oid)
                c = state[oid]
                merged.append(
                    Entry(
                        kind=Kind.RECORD,
                        step=c.step,
                        operation_id=oid,
                        state=c.state,
                        request_ids=c.request_ids,
                        version=c.version,
                    )
                )
        return tuple(merged)


class Truncate:
    """Deliberately lossy control: keep only the newest entries that fit."""

    name = "truncate"
    preserves = False

    def compact(
        self, plan: tuple[PlanStep, ...], entries: tuple[Entry, ...], budget: int
    ) -> tuple[Entry, ...]:
        start = 0
        while start < len(entries) and cost(plan, entries[start:]) > budget:
            start += 1
        return entries[start:]


class Compaction(Model):
    strategy: str
    budget: int
    tokens_before: int
    tokens_after: int
    entries_before: int
    entries_after: int
    notes_dropped: int
    summarised: tuple[str, ...]  # operation IDs merged into records
    retained: tuple[str, ...]  # operation IDs whose critical state is unchanged
    lost: tuple[str, ...]  # operation IDs whose critical state is gone or changed


Observer = Callable[[Compaction], None]


class _Saved(Model):
    plan: tuple[PlanStep, ...]
    budget: int
    entries: tuple[Entry, ...]


class ContextManager:
    def __init__(
        self,
        plan: tuple[PlanStep, ...],
        budget: int,
        strategy: Strategy,
        observer: Observer | None = None,
        entries: tuple[Entry, ...] = (),
    ) -> None:
        if budget < 1:
            raise ValueError("budget must be positive")
        if cost(plan, entries) > budget:
            raise BudgetExceeded("plan and existing entries exceed the budget")
        self.plan = plan
        self.budget = budget
        self.strategy = strategy
        self.entries = entries
        self._observer = observer

    @property
    def tokens(self) -> int:
        return cost(self.plan, self.entries)

    def append(self, entry: Entry) -> None:
        """Atomic: on any error the context is unchanged."""
        if entry.kind is not Kind.NOTE:
            if not (entry.operation_id and entry.step):
                raise ContextCorrupted("state entries need an operation ID and step")
            known = critical_state(self.entries).get(entry.operation_id)
            if known and (
                known.step != entry.step
                or (entry.operation and known.operation and entry.operation != known.operation)
            ):
                raise ContextCorrupted(f"conflicting use of operation ID {entry.operation_id}")
        candidate = (*self.entries, entry)
        before = cost(self.plan, candidate)
        if before <= self.budget:
            self.entries = candidate
            return
        compacted = self.strategy.compact(self.plan, candidate, self.budget)
        old, new = critical_state(candidate), critical_state(compacted)
        report = Compaction(
            strategy=self.strategy.name,
            budget=self.budget,
            tokens_before=before,
            tokens_after=cost(self.plan, compacted),
            entries_before=len(candidate),
            entries_after=len(compacted),
            notes_dropped=sum(e.kind is Kind.NOTE for e in candidate)
            - sum(e.kind is Kind.NOTE for e in compacted),
            summarised=tuple(
                sorted(
                    {e.operation_id for e in compacted if e.kind is Kind.RECORD and e.operation_id}
                    - {
                        e.operation_id
                        for e in candidate
                        if e.kind is Kind.RECORD and e.operation_id
                    }
                )
            ),
            lost=tuple(sorted(k for k, v in old.items() if new.get(k) != v)),
            retained=tuple(sorted(k for k, v in old.items() if new.get(k) == v)),
        )
        if self._observer:
            self._observer(report)
        if self.strategy.preserves and report.lost:
            raise InvariantViolation(f"{self.strategy.name} lost {report.lost}")
        if report.tokens_after > self.budget:
            raise BudgetExceeded(f"needs {report.tokens_after} tokens, budget {self.budget}")
        self.entries = compacted

    def save(self, path: Path) -> None:
        """Checksummed, replaced atomically."""
        body = _Saved(plan=self.plan, budget=self.budget, entries=self.entries).model_dump_json()
        temporary = path.with_suffix(".tmp")
        digest = hashlib.sha256(body.encode()).hexdigest()
        temporary.write_bytes(f"{digest}\n{body}".encode())
        os.replace(temporary, path)

    @classmethod
    def load(
        cls, path: Path, strategy: Strategy, observer: Observer | None = None
    ) -> "ContextManager":
        digest, _, body = path.read_bytes().partition(b"\n")
        if hashlib.sha256(body).hexdigest().encode() != digest:
            raise ContextCorrupted("checksum mismatch")
        try:
            saved = _Saved.model_validate_json(body, strict=False)
        except ValidationError as error:
            raise ContextCorrupted("unreadable context") from error
        return cls(saved.plan, saved.budget, strategy, observer, saved.entries)
