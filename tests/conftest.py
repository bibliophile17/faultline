from pathlib import Path

import pytest

from faultline.core.models import (
    AppendChangelog,
    BumpVersion,
    IntendedOperation,
    ProjectState,
    TaskSpec,
    ToolRequest,
)
from faultline.environment.store import Environment


@pytest.fixture
def spec() -> TaskSpec:
    return TaskSpec(
        task_id="t1",
        initial={
            "app": ProjectState(version=1, changelog=("Initial",)),
            "other": ProjectState(version=7),
        },
        intended=(
            IntendedOperation(
                operation_id="log", operation=AppendChangelog(project="app", entry="Fix bug")
            ),
            IntendedOperation(operation_id="bump", operation=BumpVersion(project="app")),
        ),
    )


@pytest.fixture
def env(tmp_path: Path, spec: TaskSpec) -> Environment:
    return Environment.create(tmp_path / "env.db", spec.initial)


def request_for(item: IntendedOperation) -> ToolRequest:
    return ToolRequest(operation_id=item.operation_id, operation=item.operation)
