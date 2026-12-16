"""Real containers. Assumes no other FAULTLINE sandbox is running on this daemon."""

import asyncio
import json
from pathlib import Path

import pytest

from faultline.core.models import (
    BumpVersion,
    IntendedOperation,
    ProjectState,
    TaskSpec,
)
from faultline.core.models import Outcome as Verdict
from faultline.environment.store import Environment
from faultline.faults.process import Point, ProcessFault
from faultline.runtime.states import ExecutionState
from faultline.sandbox.docker import DockerSandbox, ExecResult, Limits, Outcome
from faultline.sandbox.entry import Step
from faultline.sandbox.runner import run_operations
from faultline.sandbox.snapshot import Snapshot
from faultline.tracing.events import EventKind, read_events
from faultline.verification.snapshot import read_snapshot
from faultline.verification.verifier import verify
from tests.sandbox.conftest import leftover_containers

BUMP = BumpVersion(project="app")
SPEC = TaskSpec(
    task_id="t",
    initial={"app": ProjectState(version=1)},
    intended=(IntendedOperation(operation_id="op", operation=BUMP),),
)


def python(code: str, limits: Limits | None = None) -> ExecResult:
    result = asyncio.run(DockerSandbox(limits).run(["python", "-c", code]))
    assert leftover_containers() == []
    return result


@pytest.fixture
def base(tmp_path: Path) -> Snapshot:
    return Snapshot.capture(Environment.create(tmp_path / "base.db", SPEC.initial).path)


# Isolation


def test_identity_and_privileges() -> None:
    result = python(
        "import os; s=open('/proc/self/status').read().split();"
        "print(os.getuid(), s[s.index('CapEff:')+1], s[s.index('NoNewPrivs:')+1])"
    )
    assert result.stdout.split() == [b"65534", b"0000000000000000", b"1"]


def test_no_network() -> None:
    result = python("import socket; socket.create_connection(('1.1.1.1', 53), timeout=5)")
    assert result.outcome is Outcome.FAILED and "unreachable" in result.stderr.lower()


def test_root_filesystem_is_read_only() -> None:
    result = python("open('/opt/faultline/x', 'w')")
    assert result.outcome is Outcome.FAILED and "Read-only" in result.stderr


def test_host_files_environment_and_socket_are_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("s", encoding="utf-8")
    monkeypatch.setenv("FAULTLINE_HOST_SECRET", "s")
    result = python(
        f"import os; print(os.path.exists({str(secret)!r}),"
        "'FAULTLINE_HOST_SECRET' in os.environ, os.path.exists('/var/run/docker.sock'))"
    )
    assert result.stdout.split() == [b"False", b"False", b"False"]


def test_concurrent_runs_do_not_share_files_or_processes() -> None:
    code = (
        "import os,time; assert not os.listdir('/work'); open('/work/NAME','w').close();"
        "time.sleep(3); print(os.listdir('/work'), sum(p.isdigit() for p in os.listdir('/proc')))"
    )

    async def main() -> list[ExecResult]:
        sandbox = DockerSandbox(max_concurrent=2)
        return await asyncio.gather(
            *(sandbox.run(["python", "-c", code.replace("NAME", n)]) for n in ("a", "b"))
        )

    a, b = asyncio.run(main())
    assert a.stdout.split() == [b"['a']", b"3"]  # init, guard and this python only
    assert b.stdout.split() == [b"['b']", b"3"]


# Resource limits


def test_memory_limit() -> None:
    result = python("x = bytearray(512 * 1024 * 1024)", Limits(memory_mb=64, disk_mb=8))
    assert result.outcome is Outcome.OUT_OF_MEMORY


class _FlagUnset(DockerSandbox):
    """Docker reporting OOMKilled=false, as seen in CI when a child process is killed."""

    async def _cli(self, *arguments: str) -> tuple[int, str, str]:
        code, out, err = await super()._cli(*arguments)
        if arguments[0] == "inspect":
            out = json.dumps(json.loads(out) | {"OOMKilled": False})
        return code, out, err


def test_memory_kill_is_detected_without_dockers_flag() -> None:
    sandbox = _FlagUnset(Limits(memory_mb=64, disk_mb=8))
    result = asyncio.run(sandbox.run(["python", "-c", "x = bytearray(512 * 1024 * 1024)"]))
    assert (result.outcome, result.exit_code) == (Outcome.OUT_OF_MEMORY, 137)
    assert leftover_containers() == []


@pytest.mark.parametrize(
    "code",
    [
        "import os, signal; os.kill(os.getpid(), signal.SIGKILL)",
        "raise SystemExit(137)",
    ],
)
def test_exit_137_without_a_memory_kill_is_an_ordinary_failure(code: str) -> None:
    result = python(code)
    assert (result.outcome, result.exit_code) == (Outcome.FAILED, 137)


def test_disk_limit() -> None:
    result = python(
        "f=open('/work/big','wb')\nfor i in range(64): f.write(b'x'*1024*1024); f.flush()",
        Limits(disk_mb=8),
    )
    assert result.outcome is Outcome.FAILED and "No space left" in result.stderr


def test_process_limit() -> None:
    code = (
        "import subprocess\nchildren=[]\n"
        "try:\n  for i in range(100): children.append(subprocess.Popen(['python','-c',"
        "'import time; time.sleep(30)']))\n"
        "except OSError: print(len(children))"
    )
    result = python(code, Limits(pids=16))
    assert 0 < int(result.stdout) < 16


def test_wall_time_limit() -> None:
    result = python("import time; time.sleep(60)", Limits(wall_seconds=3))
    assert result.outcome is Outcome.TIMEOUT


def test_cpu_time_limit() -> None:
    result = python("while True: pass", Limits(cpu_seconds=1, wall_seconds=40))
    assert result.outcome is Outcome.FAILED and result.exit_code != 0


def test_cpu_rate_limit_is_applied() -> None:
    code = (
        "from pathlib import Path\n"
        "v2=Path('/sys/fs/cgroup/cpu.max')\n"
        "if v2.exists(): q,p=v2.read_text().split()\n"
        "else:\n  d=Path('/sys/fs/cgroup/cpu')\n"
        "  q=(d/'cpu.cfs_quota_us').read_text(); p=(d/'cpu.cfs_period_us').read_text()\n"
        "print(int(q)/int(p))"
    )
    assert float(python(code, Limits(cpus=0.5)).stdout) == 0.5


def test_output_limit() -> None:
    result = python("while True: print('x' * 10000)", Limits(output_bytes=4096))
    assert result.outcome is Outcome.OUTPUT_LIMIT and len(result.stdout) <= 4097


# Cancellation and cleanup


def test_cancellation_removes_the_container(tmp_path: Path) -> None:
    trace = tmp_path / "trace.db"

    async def main() -> None:
        sandbox = DockerSandbox(trace=trace)
        task = asyncio.create_task(sandbox.run(["python", "-c", "import time; time.sleep(60)"]))
        async with asyncio.timeout(60):
            while not leftover_containers():
                await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert leftover_containers() == []
    last = read_events(trace)[-1]
    assert (last.data["outcome"], last.data["removed"]) == ("cancelled", True)


@pytest.mark.parametrize("delay", [0.0, 0.05, 0.2])
def test_early_cancellation_leaves_nothing(delay: float) -> None:
    async def main() -> None:
        task = asyncio.create_task(
            DockerSandbox().run(["python", "-c", "import time; time.sleep(60)"])
        )
        await asyncio.sleep(delay)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert leftover_containers() == []


def test_orphans_can_be_removed() -> None:
    async def main() -> int:
        sandbox = DockerSandbox()
        code, _, err = await sandbox._cli(
            "create", "--label=faultline.sandbox=1", sandbox.image, "python", "-c", "pass"
        )
        assert code == 0, err
        return await sandbox.remove_orphans()

    assert asyncio.run(main()) == 1
    assert leftover_containers() == []


# Operations, snapshots and traces


@pytest.mark.parametrize("point", [None, *Point])
def test_recovery_holds_inside_the_sandbox(
    base: Snapshot, tmp_path: Path, point: Point | None
) -> None:
    step = Step(
        operation_id="op", operation=BUMP, fault=ProcessFault(point=point) if point else None
    )
    run = asyncio.run(run_operations(DockerSandbox(), base, [step]))
    assert run.execution.outcome is Outcome.OK and run.snapshot is not None
    assert run.results[0].state is ExecutionState.COMMITTED
    state = read_snapshot(run.snapshot.restore(tmp_path / "out.db"))
    assert verify(SPEC, state).outcome is Verdict.PASS


def test_same_snapshot_reproduces_the_same_state(base: Snapshot, tmp_path: Path) -> None:
    original = base.data
    states = []
    for name in ("one.db", "two.db"):
        run = asyncio.run(
            run_operations(DockerSandbox(), base, [Step(operation_id="op", operation=BUMP)])
        )
        assert run.snapshot
        states.append(read_snapshot(run.snapshot.restore(tmp_path / name)).projects)
    assert states[0] == states[1] and states[0]["app"].version == 2
    assert base.data == original


def test_failed_run_yields_no_snapshot(base: Snapshot) -> None:
    sandbox = DockerSandbox(Limits(wall_seconds=0.01))
    run = asyncio.run(run_operations(sandbox, base, [Step(operation_id="op", operation=BUMP)]))
    assert run.execution.outcome is Outcome.TIMEOUT
    assert run.snapshot is None and run.results == ()
    assert leftover_containers() == []


def test_trace_records_configuration_and_outcome(tmp_path: Path) -> None:
    trace = tmp_path / "trace.db"
    asyncio.run(
        DockerSandbox(Limits(memory_mb=128, disk_mb=16), trace=trace).run(["python", "-c", "pass"])
    )
    start, end = read_events(trace)
    assert (start.kind, end.kind) == (EventKind.SANDBOX_STARTED, EventKind.SANDBOX_FINISHED)
    assert start.job_id == end.job_id
    assert (start.data["memory_mb"], start.data["disk_mb"]) == (128, 16)
    assert str(start.data["image_id"]).startswith("sha256:")
    assert "--network=none" in str(start.data["flags"])
    assert (end.data["outcome"], end.data["exit_code"], end.data["removed"]) == ("ok", 0, True)


def test_context_experiment_runs_inside_the_sandbox() -> None:
    result = python(
        "from pathlib import Path\n"
        "from faultline.context.experiment import Fault, run_episode\n"
        "from faultline.context.manager import PinnedState\n"
        "r = run_episode(Path('/work'), PinnedState(), 650, faults={'s1': Fault.LOSE_RESPONSE})\n"
        "print(r.verdict, r.redundant_effects)"
    )
    assert result.stdout.split() == [b"pass", b"0"], result.stderr


def test_multi_agent_harness_runs_inside_the_sandbox() -> None:
    result = python(
        "from pathlib import Path\n"
        "from faultline.agents.suite import multi_curated\n"
        "from faultline.agents.harness import run_multi\n"
        "s = next(m for m in multi_curated() if m.scenario_id == 'ma-clean')\n"
        "r = run_multi(s, Path('/work/ma'))\n"
        "print(r.category.value, r.result.verdict.value)"
    )
    assert result.stdout.split() == [b"completed", b"pass"], result.stderr
