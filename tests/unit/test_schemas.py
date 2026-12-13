import ast
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

import faultline.verification
from faultline.core.models import AppendChangelog, BumpVersion, ProjectState, ToolRequest


@pytest.mark.parametrize(
    "build",
    [
        lambda: AppendChangelog(project="app", entry=""),
        lambda: BumpVersion(project="../etc"),
        lambda: ProjectState(version=-1),
        lambda: ProjectState.model_validate({"version": "1"}),
        lambda: ToolRequest.model_validate(
            {"operation_id": "a", "operation": {"kind": "delete_all", "project": "app"}}
        ),
        lambda: BumpVersion.model_validate({"project": "app", "amount": 5}),
    ],
)
def test_invalid_input_is_rejected(build: Callable[[], object]) -> None:
    with pytest.raises(ValidationError):
        build()


def test_verifier_imports_only_core_and_itself() -> None:
    allowed = ("faultline.core", "faultline.verification")
    for source in Path(faultline.verification.__path__[0]).glob("*.py"):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"relative import in {source.name}"
                names = [node.module or ""]
            for name in names:
                if name == "faultline" or name.startswith("faultline."):
                    assert name.startswith(allowed), f"{source.name} imports {name}"
