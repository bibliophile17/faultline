"""Runs inside the container: restore, execute with recovery, return the new database."""

import base64
import sys
from pathlib import Path

from faultline.core.models import Model, Operation
from faultline.faults.process import ProcessFault
from faultline.runtime.supervisor import OperationResult, Supervisor
from faultline.sandbox.snapshot import Snapshot


class Step(Model):
    operation_id: str
    operation: Operation
    fault: ProcessFault | None = None


class Request(Model):
    database: str
    steps: tuple[Step, ...]


class Response(Model):
    database: str
    results: tuple[OperationResult, ...]


def main() -> None:
    request = Request.model_validate_json(sys.stdin.buffer.read())
    path = Snapshot(base64.b64decode(request.database)).restore(Path("/work/env.db"))
    supervisor = Supervisor(path)
    results = tuple(supervisor.run(s.operation_id, s.operation, [s.fault]) for s in request.steps)
    database = base64.b64encode(Snapshot.capture(path).data).decode()
    print(Response(database=database, results=results).model_dump_json())


if __name__ == "__main__":
    main()
