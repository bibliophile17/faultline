from pathlib import Path

from faultline.environment.store import Environment
from faultline.tracing.compare import NormalEvent, diff_traces, normalise, render_diff
from faultline.tracing.events import EventKind, EventLog, read_events

K = EventKind


def ev(kind: EventKind, op: str = "o", **data: str | int | bool | None) -> NormalEvent:
    return NormalEvent(kind=kind, operation_id=op, data=data)


BASE = (ev(K.WORKER_EXITED, "s0", exit_code=0), ev(K.OPERATION_RESULT, "s0", state="committed"))


def test_identical_traces() -> None:
    d = diff_traces(BASE, BASE)
    assert d.identical and not d.outcome_changes
    assert "identical" in render_diff(d)


def test_missing_and_additional_events_are_located() -> None:
    extra = ev(K.WORKER_EXITED, "s0", exit_code=23)
    longer = (extra, *BASE)
    d = diff_traces(BASE, longer)
    assert [x.index for x in d.additional] == [0] and not d.missing and not d.changed
    d = diff_traces(longer, BASE)
    assert [x.index for x in d.missing] == [0] and not d.additional
    assert "only in A #0" in render_diff(d)


def test_changed_data_names_the_field_and_both_values() -> None:
    b = (BASE[0], ev(K.OPERATION_RESULT, "s0", state="failed"))
    d = diff_traces(BASE, b)
    assert len(d.changed) == 1 and not d.missing and not d.additional
    change = d.changed[0].fields[0]
    assert (change.field, change.before, change.after) == ("state", "committed", "failed")
    assert "state: committed -> failed" in render_diff(d)


def test_added_and_removed_data_fields_are_changes() -> None:
    d = diff_traces((ev(K.JOB_STARTED, "j", a=1),), (ev(K.JOB_STARTED, "j", a=1, b=2),))
    assert [(f.field, f.before, f.after) for f in d.changed[0].fields] == [("b", None, 2)]


def test_different_outcomes_are_reported_separately() -> None:
    a = (*BASE, ev(K.CONTEXT_EPISODE, "-", verdict="pass", claim="success"))
    b = (*BASE, ev(K.CONTEXT_EPISODE, "-", verdict="fail", claim="success"))
    d = diff_traces(a, b)
    assert len(d.outcome_changes) == 1 and d.outcome_changes[0].fields[0].field == "verdict"
    other = diff_traces(BASE, (BASE[0], ev(K.OPERATION_RESULT, "s0", state="failed")))
    assert other.changed and not other.outcome_changes  # a changed non-outcome event


def test_a_missing_event_in_the_middle_does_not_shift_the_rest() -> None:
    a = tuple(ev(K.JOB_STARTED, f"j{i}") for i in range(5))
    b = (*a[:2], *a[3:])
    d = diff_traces(a, b)
    assert [m.event.operation_id for m in d.missing] == ["j2"] and not d.changed


def test_real_traces_ignore_time_ids_and_volatile_fields(tmp_path: Path) -> None:
    runs = []
    for name in ("one", "two"):
        path = Environment.create(tmp_path / f"{name}.db", {}).path
        log = EventLog(path)
        log.record(
            K.WORKER_EXITED,
            f"job-{name}",
            "s0",
            f"req-{name}",
            exit_code=0,
            duration_ns=len(name) * 7,
        )
        log.record(K.JOB_FINISHED, f"job-{name}", "s0", state="committed", run_ns=len(name))
        log.close()
        runs.append(normalise(read_events(path)))
    assert diff_traces(runs[0], runs[1]).identical
    strict = normalise(read_events(tmp_path / "one.db"), ignore=frozenset())
    assert strict[0].data["duration_ns"] == 21


def test_long_reports_are_truncated_with_a_count() -> None:
    a = tuple(ev(K.JOB_STARTED, f"j{i}") for i in range(30))
    text = render_diff(diff_traces(a, ()), limit=5)
    assert "25 more only in A" in text
