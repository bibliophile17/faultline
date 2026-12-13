"""Kill a real process at each boundary and inspect what survived."""

import subprocess
import sys

import pytest

from faultline.core.models import Outcome, RequestStatus, TaskSpec, Violation
from faultline.environment.store import Boundary, Environment
from faultline.verification.snapshot import read_snapshot
from faultline.verification.verifier import verify

CHILD = """
import os, sys
from pathlib import Path
from faultline.core.models import BumpVersion, ToolRequest
from faultline.environment.store import Environment

def die(boundary, request):
    if boundary == sys.argv[2]:
        os._exit(23)

env = Environment(Path(sys.argv[1]), hook=die)
env.execute(ToolRequest(operation_id="bump", operation=BumpVersion(project="app")))
"""


@pytest.mark.parametrize(
    ("boundary", "status", "version"),
    [
        (Boundary.AFTER_RECEIVE, RequestStatus.RECEIVED, 1),
        (Boundary.BEFORE_COMMIT, RequestStatus.RECEIVED, 1),
        (Boundary.AFTER_COMMIT, RequestStatus.COMMITTED, 2),
    ],
)
def test_state_after_process_death(
    env: Environment, spec: TaskSpec, boundary: Boundary, status: RequestStatus, version: int
) -> None:
    result = subprocess.run(
        [sys.executable, "-c", CHILD, str(env.path), boundary.value], timeout=60, check=False
    )
    assert result.returncode == 23
    snapshot = read_snapshot(env.path)
    assert [r.status for r in snapshot.requests] == [status]
    assert snapshot.projects["app"].version == version
    assert len(snapshot.effects) == version - 1
    verdict = verify(spec, snapshot)
    unsettled = status is RequestStatus.RECEIVED
    assert verdict.outcome is (Outcome.INCONCLUSIVE if unsettled else Outcome.FAIL)
    assert unsettled == any(f.violation is Violation.UNSETTLED_REQUEST for f in verdict.findings)
