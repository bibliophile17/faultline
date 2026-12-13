"""Judges a snapshot against the oracle. Takes no agent input, by design."""

from collections import Counter

from faultline.core.models import (
    AppendChangelog,
    Finding,
    Operation,
    Outcome,
    ProjectState,
    RequestStatus,
    Snapshot,
    TaskSpec,
    Verdict,
    Violation,
)


def _apply(
    initial: dict[str, ProjectState], operations: list[Operation]
) -> dict[str, tuple[int, Counter[str]]]:
    """Expected (version, changelog multiset). Order of concurrent appends is not judged."""
    state = {n: (p.version, Counter(p.changelog)) for n, p in initial.items()}
    for op in operations:
        if op.project not in state:
            continue
        version, log = state[op.project]
        if isinstance(op, AppendChangelog):
            state[op.project] = (version, log + Counter([op.entry]))
        else:
            state[op.project] = (version + 1, log)
    return state


def verify(spec: TaskSpec, snapshot: Snapshot) -> Verdict:
    findings: list[Finding] = []

    def add(violation: Violation, subject: str, message: str) -> None:
        findings.append(Finding(violation=violation, subject=subject, message=message))

    unsettled = [r for r in snapshot.requests if r.status is RequestStatus.RECEIVED]
    for record in unsettled:
        add(Violation.UNSETTLED_REQUEST, record.request_id, "outcome not yet known")

    expected = _apply(spec.initial, [i.operation for i in spec.intended])

    # 1. State against the oracle. This does not depend on operation IDs.
    for item in spec.intended:
        if item.operation.project not in spec.initial:
            add(Violation.UNKNOWN_PROJECT, item.operation.project, "oracle names no such project")
    for name in snapshot.projects.keys() - expected.keys():
        add(Violation.UNEXPECTED_PROJECT, name, "project should not exist")
    for name, (version, log) in expected.items():
        actual = snapshot.projects.get(name)
        if actual is None:
            add(Violation.UNKNOWN_PROJECT, name, "project is missing")
            continue
        if actual.version != version:
            add(Violation.WRONG_VERSION, name, f"expected {version}, found {actual.version}")
        start = spec.initial[name].changelog
        if actual.changelog[: len(start)] != start or Counter(actual.changelog) != log:
            add(Violation.WRONG_CHANGELOG, name, "entries differ from oracle")

    # 2. Effect multiplicity, attributed through operation IDs.
    by_delivery = {r.delivery_id: r for r in snapshot.requests}
    applied: Counter[str] = Counter()
    intended = {i.operation_id: i.operation for i in spec.intended}
    for effect in snapshot.effects:
        request = by_delivery.get(effect.delivery_id)
        if request is None:
            add(Violation.UNINTENDED_EFFECT, str(effect.seq), "effect has no recorded request")
            continue
        operation_id = request.operation_id
        if intended.get(operation_id) != effect.operation:
            add(Violation.UNINTENDED_EFFECT, operation_id, "effect was not requested by the task")
        else:
            applied[operation_id] += 1
    for operation_id in intended:
        count = applied[operation_id]
        if count == 0:
            add(Violation.MISSING_EFFECT, operation_id, "effect never happened")
        elif count > 1:
            add(Violation.DUPLICATE_EFFECT, operation_id, f"effect happened {count} times")

    # 3. State must be explainable by the ledger (catches out-of-band writes).
    replayed = _apply(spec.initial, [e.operation for e in snapshot.effects])
    observed = {n: (p.version, Counter(p.changelog)) for n, p in snapshot.projects.items()}
    if replayed != observed:
        add(Violation.LEDGER_STATE_MISMATCH, "environment", "ledger does not explain state")

    decided = Outcome.FAIL if findings else Outcome.PASS
    # An in-flight write may still land, so nothing is final until all requests settle.
    outcome = Outcome.INCONCLUSIVE if unsettled else decided
    return Verdict(task_id=spec.task_id, outcome=outcome, findings=tuple(findings))
