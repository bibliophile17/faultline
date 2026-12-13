"""Parent process: launches, times out, kills and recovers workers."""

import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from faultline.core.models import Model, Operation, ToolResponse
from faultline.environment.executions import Action, ExecutionStore
from faultline.faults.process import ProcessFault
from faultline.runtime.states import ExecutionState

_REAP_TIMEOUT = 30.0
CPU_PREFIX = "cpu_ns="


def worker_command(path: Path, request_id: str, fault: ProcessFault | None) -> list[str]:
    command = [sys.executable, "-m", "faultline.runtime.worker", str(path), request_id]
    if fault is not None:
        command.append(fault.model_dump_json())
    return command


def parse_output(output: str) -> tuple[ToolResponse | None, int | None]:
    """(acknowledgement, worker CPU ns). Missing or garbled parts are None."""
    acknowledgement: ToolResponse | None = None
    cpu_ns: int | None = None
    for line in output.splitlines():
        if line.startswith(CPU_PREFIX) and line[len(CPU_PREFIX) :].isdigit():
            cpu_ns = int(line[len(CPU_PREFIX) :])
            continue
        try:
            acknowledgement = ToolResponse.model_validate_json(line, strict=False)
        except ValidationError:
            continue  # not an acknowledgement: the environment decides
    return acknowledgement, cpu_ns


class WorkerReport(Model):
    """What the parent saw of a process. Diagnostic only, never proof of an effect."""

    request_id: str
    exit_code: int | None
    killed: bool
    acknowledgement: ToolResponse | None


class OperationResult(Model):
    operation_id: str
    state: ExecutionState  # derived from the environment, not from workers
    reason: Action | None
    workers: tuple[WorkerReport, ...]


class Supervisor:
    def __init__(
        self,
        path: Path,
        *,
        timeout: float = 30.0,
        max_attempts: int = 3,
        busy_timeout: float = 10.0,
    ) -> None:
        if max_attempts < 1 or timeout <= 0:
            raise ValueError("max_attempts and timeout must be positive")
        self.store = ExecutionStore(path, busy_timeout)
        self.store.initialize()
        self.timeout = timeout
        self.max_attempts = max_attempts

    def run(
        self,
        operation_id: str,
        operation: Operation,
        faults: Sequence[ProcessFault | None] = (),
    ) -> OperationResult:
        """Run or recover one operation. faults[i] applies to the i-th worker of this call.

        max_attempts counts persisted attempts, so it holds across parent restarts.
        """
        workers: list[WorkerReport] = []
        final = {
            Action.ALREADY_COMMITTED: ExecutionState.COMMITTED,
            Action.ALREADY_FAILED: ExecutionState.FAILED,
            Action.EXHAUSTED: ExecutionState.INTERRUPTED,
            Action.AMBIGUOUS: ExecutionState.UNKNOWN,
        }
        while True:
            try:
                decision = self.store.reconcile(operation_id, operation, self.max_attempts)
            except sqlite3.OperationalError:
                # Cannot observe the environment, so cannot justify another attempt.
                return self._result(operation_id, ExecutionState.UNKNOWN, None, workers)
            if decision.request_id is None:
                return self._result(operation_id, final[decision.action], decision.action, workers)
            fault = faults[len(workers)] if len(workers) < len(faults) else None
            workers.append(self._launch(decision.request_id, fault))

    def _launch(self, request_id: str, fault: ProcessFault | None) -> WorkerReport:
        command = worker_command(self.store.path, request_id, fault)
        killed = False
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
            try:
                output, _ = process.communicate(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                killed = True
                output, _ = process.communicate(timeout=_REAP_TIMEOUT)
            except BaseException:
                process.kill()  # do not leave a worker behind on Ctrl+C
                raise
        acknowledgement, _ = parse_output(output)
        return WorkerReport(
            request_id=request_id,
            exit_code=process.returncode,
            killed=killed,
            acknowledgement=acknowledgement,
        )

    @staticmethod
    def _result(
        operation_id: str,
        state: ExecutionState,
        reason: Action | None,
        workers: list[WorkerReport],
    ) -> OperationResult:
        return OperationResult(
            operation_id=operation_id, state=state, reason=reason, workers=tuple(workers)
        )
