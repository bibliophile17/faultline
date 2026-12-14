import hashlib
import json
import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from faultline.context.experiment import make_plan
from faultline.context.manager import (
    BudgetExceeded,
    Compaction,
    ContextCorrupted,
    ContextManager,
    Entry,
    FullHistory,
    InvariantViolation,
    Kind,
    PinnedState,
    Strategy,
    Truncate,
    cost,
    critical_state,
    estimate_tokens,
)
from faultline.core.models import BumpVersion
from faultline.runtime.states import ExecutionState as S

PLAN = make_plan(4)
OUTCOMES = [None, S.COMMITTED, S.FAILED, S.INTERRUPTED, S.UNKNOWN]


def intent(i: int) -> Entry:
    p = PLAN[i]
    return Entry(kind=Kind.INTENT, step=p.step, operation_id=p.step, operation=p.operation)


def outcome(i: int, state: S) -> Entry:
    return Entry(
        kind=Kind.OUTCOME,
        step=PLAN[i].step,
        operation_id=PLAN[i].step,
        state=state,
        request_ids=(f"r{i}a", f"r{i}b"),
        version=i,
    )


def note(size: int = 200) -> Entry:
    return Entry(kind=Kind.NOTE, text="n" * size)


history = st.lists(
    st.tuples(st.integers(0, 3), st.sampled_from(OUTCOMES), st.integers(0, 400)), max_size=12
)


@settings(max_examples=150, deadline=None, derandomize=True, database=None)
@given(steps=history, budget=st.integers(100, 900), lossy=st.booleans())
def test_budget_is_never_exceeded_and_pinned_never_loses(
    steps: list[tuple[int, S | None, int]], budget: int, lossy: bool
) -> None:
    strategy: Strategy = Truncate() if lossy else PinnedState()
    context = ContextManager(PLAN, budget, strategy)
    accepted: list[Entry] = []
    for i, state, size in steps:
        entries = [intent(i), *([outcome(i, state)] if state else []), note(size)]
        for entry in entries:
            before = context.entries
            try:
                context.append(entry)
                accepted.append(entry)
            except BudgetExceeded:
                assert context.entries == before  # atomic
            assert context.tokens <= budget
    if not lossy:
        assert critical_state(context.entries) == critical_state(tuple(accepted))


def test_compaction_preserves_pending_results_and_recovery_metadata() -> None:
    reports: list[Compaction] = []
    context = ContextManager(PLAN, 10_000, PinnedState())
    for entry in (intent(0), outcome(0, S.COMMITTED), note(2000), intent(1), outcome(1, S.UNKNOWN)):
        context.append(entry)
    context.append(intent(2))
    before = critical_state(context.entries)
    context.budget = cost(PLAN, context.entries) - 450
    context._observer = reports.append
    context.append(note(1))

    assert critical_state(context.entries) == before
    assert before["s0"].request_ids == ("r0a", "r0b") and before["s0"].version == 0
    assert before["s1"].operation is not None and before["s2"].state is None
    assert reports[0].lost == () and reports[0].notes_dropped >= 1
    assert reports[0].tokens_after < reports[0].tokens_before


def test_settled_operations_are_summarised_and_unsettled_kept_verbatim() -> None:
    reports: list[Compaction] = []
    entries = (intent(0), outcome(0, S.COMMITTED), intent(1))
    context = ContextManager(PLAN, cost(PLAN, entries), PinnedState(), reports.append, entries)
    before = critical_state((*entries, intent(2)))
    context.append(intent(2))  # no notes to drop, so room must come from merging
    assert [e.kind for e in context.entries if e.operation_id == "s0"] == [Kind.RECORD]
    assert intent(1) in context.entries
    assert reports[0].summarised == ("s0",)
    assert critical_state(context.entries) == before


def test_full_history_refuses_rather_than_drops() -> None:
    context = ContextManager(PLAN, cost(PLAN, (intent(0),)), FullHistory(), entries=(intent(0),))
    with pytest.raises(BudgetExceeded):
        context.append(note())
    assert context.entries == (intent(0),)


def test_required_state_over_budget_raises() -> None:
    with pytest.raises(BudgetExceeded):
        ContextManager(PLAN, 10, PinnedState())


def test_lossy_compaction_is_reported() -> None:
    reports: list[Compaction] = []
    entries = (intent(0),)  # pending: losing it loses the operation ID
    context = ContextManager(PLAN, cost(PLAN, entries), Truncate(), reports.append, entries)
    context.append(intent(1))
    assert "s0" in reports[0].lost


def test_strategy_that_promises_preservation_is_checked() -> None:
    class Liar(Truncate):
        preserves = True

    entries = (intent(0),)
    context = ContextManager(PLAN, cost(PLAN, entries), Liar(), entries=entries)
    with pytest.raises(InvariantViolation):
        context.append(intent(1))
    assert context.entries == entries


def test_conflicting_operation_id_is_rejected() -> None:
    context = ContextManager(PLAN, 10_000, PinnedState())
    context.append(intent(0))
    with pytest.raises(ContextCorrupted):
        context.append(
            Entry(
                kind=Kind.INTENT, step="s0", operation_id="s0", operation=BumpVersion(project="x")
            )
        )


def test_save_load_round_trip_and_corruption(tmp_path: Path) -> None:
    path = tmp_path / "context.json"
    context = ContextManager(PLAN, 10_000, PinnedState())
    context.append(intent(0))
    context.save(path)
    assert ContextManager.load(path, PinnedState()).entries == context.entries
    path.write_bytes(path.read_bytes().replace(b'"s0"', b'"s9"'))
    with pytest.raises(ContextCorrupted):
        ContextManager.load(path, PinnedState())


def test_estimator_is_bytes_over_four_rounded_up_and_counts_bytes_not_characters() -> None:
    for text in ("", "x" * 7, "x" * 400, "é" * 100):
        e = Entry(kind=Kind.NOTE, text=text)
        raw = len(e.model_dump_json(exclude_defaults=True).encode())
        assert estimate_tokens(e) == math.ceil(raw / 4)
        assert estimate_tokens(e) == estimate_tokens(e.model_copy())
    narrow, wide = note(100), Entry(kind=Kind.NOTE, text="é" * 100)
    assert estimate_tokens(wide) > estimate_tokens(narrow)  # two bytes per character


def test_critical_state_alone_over_budget_raises_and_changes_nothing() -> None:
    entries = (intent(0), intent(1), intent(2))  # three pending operations: all critical
    context = ContextManager(PLAN, cost(PLAN, entries), PinnedState(), entries=entries)
    before = context.entries
    with pytest.raises(BudgetExceeded):
        context.append(intent(3))
    assert context.entries == before and critical_state(before).keys() == {"s0", "s1", "s2"}


def test_pinned_never_drops_records_even_when_that_is_the_only_option() -> None:
    plan = make_plan(5)
    records = tuple(
        Entry(
            kind=Kind.RECORD,
            step=p.step,
            operation_id=p.step,
            state=S.COMMITTED,
            request_ids=(f"r{i}",),
            version=i,
        )
        for i, p in enumerate(plan[:4])
    )
    context = ContextManager(plan, cost(plan, records), PinnedState(), entries=records)
    pending = Entry(kind=Kind.INTENT, step="s4", operation_id="s4", operation=plan[4].operation)
    with pytest.raises(BudgetExceeded):
        context.append(pending)  # nothing is droppable, so the manager refuses
    assert context.entries == records
    assert set(critical_state(context.entries)) == {"s0", "s1", "s2", "s3"}


def test_compaction_report_names_retained_and_summarised_operations() -> None:
    reports: list[Compaction] = []
    entries = (intent(0), outcome(0, S.COMMITTED), intent(1))
    context = ContextManager(PLAN, cost(PLAN, entries), PinnedState(), reports.append, entries)
    context.append(intent(2))
    assert reports[0].retained == ("s0", "s1", "s2") and reports[0].lost == ()
    lossy: list[Compaction] = []
    context = ContextManager(PLAN, cost(PLAN, (intent(0),)), Truncate(), lossy.append, (intent(0),))
    context.append(intent(1))
    assert lossy[0].lost == ("s0",) and "s0" not in lossy[0].retained


def _write(path: Path, body: bytes) -> None:
    path.write_bytes(hashlib.sha256(body).hexdigest().encode() + b"\n" + body)


@pytest.mark.parametrize("damage", ["empty", "truncated", "bad_json", "wrong_schema", "bad_enum"])
def test_every_kind_of_damaged_context_file_is_rejected(tmp_path: Path, damage: str) -> None:
    path = tmp_path / "context.json"
    context = ContextManager(PLAN, 10_000, PinnedState())
    context.append(intent(0))
    context.save(path)
    good = path.read_bytes()
    if damage == "empty":
        path.write_bytes(b"")
    elif damage == "truncated":
        path.write_bytes(good[: len(good) // 2])
    elif damage == "bad_json":
        _write(path, b"{not json")  # checksum is valid; the content is not
    elif damage == "wrong_schema":
        _write(path, json.dumps({"plan": [], "budget": "many", "entries": []}).encode())
    else:
        _write(path, good.partition(b"\n")[2].replace(b'"intent"', b'"mystery"'))
    with pytest.raises(ContextCorrupted):
        ContextManager.load(path, PinnedState())


def test_a_state_entry_without_an_operation_id_is_rejected_atomically() -> None:
    context = ContextManager(PLAN, 10_000, PinnedState())
    context.append(intent(0))
    before = context.entries
    with pytest.raises(ContextCorrupted):
        context.append(Entry(kind=Kind.OUTCOME, state=S.COMMITTED))
    assert context.entries == before
