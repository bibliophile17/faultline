"""Read-only observation of the environment, independent of the code that writes it."""

import sqlite3
from contextlib import closing
from pathlib import Path

from pydantic import TypeAdapter

from faultline.core.models import (
    EffectRecord,
    Operation,
    ProjectState,
    RequestRecord,
    RequestStatus,
    Snapshot,
)

_OPERATION: TypeAdapter[Operation] = TypeAdapter(Operation)


def read_snapshot(path: Path) -> Snapshot:
    uri = f"{path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, isolation_level=None, timeout=10)) as db:
        db.execute("BEGIN")  # one consistent view across all four reads
        projects = {
            name: ProjectState(
                version=version,
                changelog=tuple(
                    row[0]
                    for row in db.execute(
                        "SELECT entry FROM changelog WHERE project = ? ORDER BY id", (name,)
                    )
                ),
            )
            for name, version in db.execute("SELECT name, version FROM projects").fetchall()
        }
        requests = tuple(
            RequestRecord(
                delivery_id=d,
                operation_id=o,
                request_id=r,
                status=RequestStatus(s),
                operation=_OPERATION.validate_json(p),
            )
            for d, o, r, p, s in db.execute(
                "SELECT delivery_id, operation_id, request_id, operation, status "
                "FROM requests ORDER BY delivery_id"
            )
        )
        effects = tuple(
            EffectRecord(seq=q, delivery_id=d, operation=_OPERATION.validate_json(p))
            for q, d, p in db.execute(
                "SELECT seq, delivery_id, operation FROM effects ORDER BY seq"
            )
        )
        db.execute("COMMIT")
    return Snapshot(projects=projects, requests=requests, effects=effects)
