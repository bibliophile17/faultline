"""Compare two execution traces.

Traces are read through the existing `Event` type. Fields that differ on every run (event
sequence number, job ID, request ID, wall-clock and monotonic time) are never compared, and
data fields that measure time or name a process can be excluded with `ignore`.
"""

import difflib
import hashlib
import json
from collections.abc import Iterable

from faultline.core.models import Model
from faultline.tracing.events import Event, EventKind, Value

VOLATILE = frozenset({"pid", "run_ns", "duration_ns", "cpu_ns", "queue_ns", "wait_ns"})
OUTCOME_KINDS = frozenset(
    {EventKind.CONTEXT_EPISODE, EventKind.JOB_FINISHED, EventKind.SANDBOX_FINISHED}
)


class NormalEvent(Model):
    """An event stripped of everything that is not reproducible."""

    kind: EventKind
    operation_id: str
    data: dict[str, Value]


def normalise(
    events: Iterable[Event], ignore: frozenset[str] = VOLATILE
) -> tuple[NormalEvent, ...]:
    return tuple(
        NormalEvent(
            kind=e.kind,
            operation_id=e.operation_id,
            data={k: v for k, v in e.data.items() if k not in ignore},
        )
        for e in events
    )


def digest(events: tuple[NormalEvent, ...]) -> str:
    body = json.dumps([e.model_dump(mode="json") for e in events], sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


class Located(Model):
    index: int
    event: NormalEvent


class FieldChange(Model):
    field: str
    before: Value
    after: Value


class Changed(Model):
    index_a: int
    index_b: int
    kind: EventKind
    operation_id: str
    fields: tuple[FieldChange, ...]


class TraceDiff(Model):
    missing: tuple[Located, ...]  # in A, not in B
    additional: tuple[Located, ...]  # in B, not in A
    changed: tuple[Changed, ...]
    outcome_changes: tuple[Changed, ...]  # `changed` restricted to outcome events
    events_a: int
    events_b: int

    @property
    def identical(self) -> bool:
        return not (self.missing or self.additional or self.changed)


def _fingerprint(event: NormalEvent) -> str:
    return json.dumps(event.model_dump(mode="json"), sort_keys=True)


def _fields(a: NormalEvent, b: NormalEvent) -> tuple[FieldChange, ...]:
    return tuple(
        FieldChange(field=k, before=a.data.get(k), after=b.data.get(k))
        for k in sorted(a.data.keys() | b.data.keys())
        if k not in a.data or k not in b.data or a.data[k] != b.data[k]
    )


def diff_traces(a: tuple[NormalEvent, ...], b: tuple[NormalEvent, ...]) -> TraceDiff:
    """Align on whole events, then pair what is left over by kind and operation.

    Events that are equal in every compared field are matched first. In each remaining gap,
    events are paired in order when kind and operation ID agree (a changed event); the rest
    are missing from B or additional in B.
    """
    matcher = difflib.SequenceMatcher(
        a=[_fingerprint(e) for e in a], b=[_fingerprint(e) for e in b], autojunk=False
    )
    missing: list[Located] = []
    additional: list[Located] = []
    changed: list[Changed] = []
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op == "equal":
            continue
        left, right = list(range(a0, a1)), list(range(b0, b1))
        while left and right:
            i, j = left[0], right[0]
            if (a[i].kind, a[i].operation_id) == (b[j].kind, b[j].operation_id):
                changed.append(
                    Changed(
                        index_a=i,
                        index_b=j,
                        kind=a[i].kind,
                        operation_id=a[i].operation_id,
                        fields=_fields(a[i], b[j]),
                    )
                )
                left.pop(0)
                right.pop(0)
            elif len(left) >= len(right):
                missing.append(Located(index=i, event=a[i]))
                left.pop(0)
            else:
                additional.append(Located(index=j, event=b[j]))
                right.pop(0)
        missing.extend(Located(index=i, event=a[i]) for i in left)
        additional.extend(Located(index=j, event=b[j]) for j in right)
    return TraceDiff(
        missing=tuple(missing),
        additional=tuple(additional),
        changed=tuple(changed),
        outcome_changes=tuple(c for c in changed if c.kind in OUTCOME_KINDS),
        events_a=len(a),
        events_b=len(b),
    )


def _describe(event: NormalEvent) -> str:
    data = ", ".join(f"{k}={v}" for k, v in sorted(event.data.items()) if v not in ("", None))
    return f"{event.kind} [{event.operation_id}] {data}".rstrip()


def render_diff(diff: TraceDiff, name_a: str = "A", name_b: str = "B", limit: int = 12) -> str:
    lines = [f"Trace comparison: {name_a} ({diff.events_a} events) vs {name_b} ({diff.events_b})"]
    if diff.identical:
        return lines[0] + "\n  identical"
    lines.append(
        f"  {len(diff.missing)} missing, {len(diff.additional)} additional, "
        f"{len(diff.changed)} changed ({len(diff.outcome_changes)} in outcome events)"
    )
    for title, items in (
        ("only in " + name_a, diff.missing),
        ("only in " + name_b, diff.additional),
    ):
        for item in items[:limit]:
            lines.append(f"  - {title} #{item.index}: {_describe(item.event)}")
        if len(items) > limit:
            lines.append(f"  - ... {len(items) - limit} more {title}")
    for c in diff.changed[:limit]:
        change = "; ".join(f"{f.field}: {f.before} -> {f.after}" for f in c.fields)
        lines.append(f"  ~ {c.kind} [{c.operation_id}] #{c.index_a}/#{c.index_b}: {change}")
    if len(diff.changed) > limit:
        lines.append(f"  ~ ... {len(diff.changed) - limit} more changed")
    return "\n".join(lines)
