"""Apply operations to a snapshot inside a sandbox."""

import base64
from collections.abc import Sequence

from pydantic import ValidationError

from faultline.runtime.supervisor import OperationResult
from faultline.sandbox.docker import DockerSandbox, ExecResult, Outcome, SandboxError
from faultline.sandbox.entry import Request, Response, Step
from faultline.sandbox.snapshot import Snapshot


class SandboxRun:
    def __init__(
        self,
        execution: ExecResult,
        snapshot: Snapshot | None,
        results: tuple[OperationResult, ...],
    ) -> None:
        self.execution = execution
        self.snapshot = snapshot  # None unless the run succeeded: all or nothing
        self.results = results


async def run_operations(
    sandbox: DockerSandbox, snapshot: Snapshot, steps: Sequence[Step]
) -> SandboxRun:
    request = Request(database=base64.b64encode(snapshot.data).decode(), steps=tuple(steps))
    execution = await sandbox.run(
        ["python", "-m", "faultline.sandbox.entry"], request.model_dump_json().encode()
    )
    if execution.outcome is not Outcome.OK:
        return SandboxRun(execution, None, ())
    try:
        response = Response.model_validate_json(execution.stdout, strict=False)
        output = Snapshot(base64.b64decode(response.database, validate=True))
    except (ValidationError, ValueError) as error:
        raise SandboxError("sandbox returned an unreadable result") from error
    return SandboxRun(execution, output, response.results)
