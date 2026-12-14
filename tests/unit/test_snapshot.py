from pathlib import Path

import pytest
from pydantic import ValidationError

from faultline.core.models import BumpVersion, ProjectState, ToolRequest
from faultline.environment.store import Environment
from faultline.sandbox.docker import Limits, container_flags
from faultline.sandbox.snapshot import Snapshot, SnapshotError
from faultline.verification.snapshot import read_snapshot


def bump(environment: Environment) -> None:
    environment.execute(ToolRequest(operation_id="op", operation=BumpVersion(project="app")))


@pytest.fixture
def env(tmp_path: Path) -> Environment:
    return Environment.create(tmp_path / "env.db", {"app": ProjectState(version=1)})


def test_restore_returns_to_captured_state(env: Environment, tmp_path: Path) -> None:
    bump(env)
    before = read_snapshot(env.path)
    snapshot = Snapshot.capture(env.path)
    bump(env)  # later changes must not appear in the restore
    restored = snapshot.restore(tmp_path / "restored.db")
    assert read_snapshot(restored) == before


def test_each_restore_is_independent(env: Environment, tmp_path: Path) -> None:
    snapshot = Snapshot.capture(env.path)
    first = Environment(snapshot.restore(tmp_path / "a.db"))
    second = snapshot.restore(tmp_path / "b.db")
    bump(first)
    assert read_snapshot(second).projects["app"].version == 1
    assert read_snapshot(env.path).projects["app"].version == 1


def test_save_and_load_checks_digest(env: Environment, tmp_path: Path) -> None:
    snapshot = Snapshot.capture(env.path)
    snapshot.save(tmp_path / "s.bin")
    assert Snapshot.load(tmp_path / "s.bin", snapshot.digest).data == snapshot.data
    (tmp_path / "s.bin").write_bytes(snapshot.data[:-1] + b"x")
    with pytest.raises(SnapshotError):
        Snapshot.load(tmp_path / "s.bin", snapshot.digest)


def test_restore_refuses_overwrite_and_corrupt_data(env: Environment, tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        Snapshot.capture(env.path).restore(env.path)
    with pytest.raises(SnapshotError):
        Snapshot(b"not a database" * 100).restore(tmp_path / "bad.db")
    assert not (tmp_path / "bad.db").exists()


def test_disk_must_fit_inside_memory() -> None:
    with pytest.raises(ValidationError):
        Limits(memory_mb=64, disk_mb=64)


def test_flags_never_mount_the_host() -> None:
    flags = " ".join(container_flags(Limits()))
    assert "--network=none" in flags and "--read-only" in flags and "--cap-drop=ALL" in flags
    assert not any(word in flags for word in ("--volume", "--mount", "-v ", "--privileged"))
