import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from faultline.environment.store import Environment
from faultline.tracing.events import EventKind, EventLog, read_events


def test_events_persist_in_order_and_are_append_only(tmp_path: Path) -> None:
    path = Environment.create(tmp_path / "env.db", {}).path
    log = EventLog(path)
    for i in range(20):
        log.record(EventKind.JOB_STARTED, "j", "op", n=i)
    log.close()
    assert [e.data["n"] for e in read_events(path)] == list(range(20))
    with closing(sqlite3.connect(path)) as db:
        for sql in ("DELETE FROM events", "UPDATE events SET kind = 'x'"):
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(sql)


def test_failed_event_write_is_counted(tmp_path: Path) -> None:
    path = Environment.create(tmp_path / "env.db", {}).path
    log = EventLog(path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TABLE events")
    log.record(EventKind.JOB_STARTED, "j", "op")
    log.close()
    assert log.dropped == 1
