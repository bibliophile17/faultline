"""Process-tree handling. The Windows branch is checked here only for the commands it issues;
it has not been run on Windows by the author. See the README for the Windows validation steps."""

import subprocess
import sys

import pytest

from faultline.evals import proc


def test_posix_children_lead_their_own_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert proc.popen_kwargs() == {"start_new_session": True}


def test_windows_children_get_a_new_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 512, raising=False)
    assert proc.popen_kwargs() == {"creationflags": 512}


def test_windows_kill_uses_taskkill_on_the_whole_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(sys, "platform", "win32")

    def fake(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake)
    proc.kill_tree(4321)
    assert calls == [["taskkill", "/PID", "4321", "/T", "/F"]]


def test_windows_kill_tolerates_a_missing_taskkill(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: object, **k: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "run", boom)
    proc.kill_tree(1)  # must not raise


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_posix_kill_takes_down_grandchildren() -> None:
    code = (
        "import subprocess,sys,time;"
        "subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']);"
        "print('up',flush=True);time.sleep(60)"
    )
    p = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, **proc.popen_kwargs()
    )
    assert p.stdout is not None and p.stdout.readline().strip() == b"up"
    proc.kill_tree(p.pid)
    p.wait(10)
    p.stdout.close()
    assert p.returncode != 0
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    assert "time.sleep(60)" not in "\n".join(
        line for line in ps.splitlines() if "ps -eo" not in line and "pytest" not in line
    )
