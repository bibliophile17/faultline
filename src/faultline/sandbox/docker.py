"""Run code in a locked-down, disposable container. There is no host fallback."""

import asyncio
import contextlib
import json
import os
import time
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from faultline.core.models import Model, new_id
from faultline.runtime.asyncutil import finish
from faultline.sandbox import guard
from faultline.tracing.events import EventKind, EventLog

LABEL = "faultline.sandbox"
DEFAULT_IMAGE = "faultline-sandbox:0.1"
_CLI_TIMEOUT = 60.0
_STDERR_KEEP = 4096
MiB = 1024 * 1024
_GUARD_SOURCE = Path(guard.__file__).read_text(encoding="utf-8")


class SandboxUnavailable(RuntimeError):
    """Isolation cannot be provided, so nothing was executed."""


class SandboxError(RuntimeError):
    pass


class Limits(Model):
    cpus: float = Field(default=1.0, gt=0)
    memory_mb: int = Field(default=256, ge=32)  # includes the tmpfs; swap is disabled
    disk_mb: int = Field(default=64, ge=1)  # size of the only writable mount
    pids: int = Field(default=64, ge=8)
    wall_seconds: float = Field(default=60.0, gt=0)
    cpu_seconds: int = Field(default=60, ge=1)  # per process
    output_bytes: int = Field(default=16 * MiB, ge=1024)

    @model_validator(mode="after")
    def _memory_covers_disk(self) -> "Limits":
        if self.disk_mb >= self.memory_mb:
            raise ValueError("memory_mb must exceed disk_mb because tmpfs uses memory")
        return self


class Outcome(StrEnum):
    OK = "ok"
    FAILED = "failed"
    TIMEOUT = "timeout"
    OUT_OF_MEMORY = "out_of_memory"
    OUTPUT_LIMIT = "output_limit"
    CANCELLED = "cancelled"
    ERROR = "error"  # the sandbox itself could not run


class ExecResult(Model):
    run_id: str
    outcome: Outcome
    exit_code: int | None
    stdout: bytes
    stderr: str
    duration_ns: int
    docker_oom_flag: bool = False  # Docker's .State.OOMKilled
    oom_kills: int | None = None  # kernel counter; None if it could not be reported
    dropped_events: int = 0  # trace rows that could not be written


def split_report(stderr: bytes, nonce: str) -> tuple[bytes, int | None]:
    """Remove the guard's report from stderr and return the OOM-kill count."""
    marker = f"\n{guard.PREFIX} {nonce} oom_kill=".encode()
    before, found, after = stderr.rpartition(marker)
    if not found:
        return stderr, None
    value, _, rest = after.partition(b"\n")
    return before + rest, int(value) if value.isdigit() else None


def classify(
    *, output_overflow: bool, timed_out: bool, oom_flag: bool, oom_kills: int | None, exit_code: int
) -> Outcome:
    """Exit code 137 alone is never treated as out of memory."""
    if output_overflow:
        return Outcome.OUTPUT_LIMIT
    if timed_out:
        return Outcome.TIMEOUT
    # A command that survived the loss of a child and exited 0 counts as succeeded.
    if oom_flag or (exit_code != 0 and oom_kills):
        return Outcome.OUT_OF_MEMORY
    return Outcome.OK if exit_code == 0 else Outcome.FAILED


def container_flags(limits: Limits) -> list[str]:
    return [
        "--pull=never",
        "--network=none",
        "--read-only",
        f"--tmpfs=/work:rw,noexec,nosuid,nodev,size={limits.disk_mb}m,mode=1777",
        f"--memory={limits.memory_mb}m",
        f"--memory-swap={limits.memory_mb}m",
        f"--cpus={limits.cpus}",
        f"--pids-limit={limits.pids}",
        f"--ulimit=cpu={limits.cpu_seconds}:{limits.cpu_seconds}",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--ipc=private",
        "--log-driver=none",  # otherwise output is also written to the host's disk
        "--init",
        "--workdir=/work",
    ]


class DockerSandbox:
    def __init__(
        self,
        limits: Limits | None = None,
        *,
        image: str | None = None,
        docker: str = "docker",
        max_concurrent: int = 2,
        trace: Path | None = None,
    ) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be positive")
        self.limits = limits or Limits()
        self.image = image or os.environ.get("FAULTLINE_SANDBOX_IMAGE", DEFAULT_IMAGE)
        self.docker = docker
        self.trace = trace
        self._slots = asyncio.Semaphore(max_concurrent)

    async def _cli(self, *arguments: str) -> tuple[int, str, str]:
        try:
            process = await asyncio.create_subprocess_exec(
                self.docker,
                *arguments,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as error:
            raise SandboxUnavailable(f"cannot run {self.docker!r}: {error}") from error
        try:
            out, err = await asyncio.wait_for(process.communicate(), _CLI_TIMEOUT)
        except BaseException:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
            await finish(process.wait())
            raise
        assert process.returncode is not None
        return process.returncode, out.decode(errors="replace"), err.decode(errors="replace")

    async def check(self) -> dict[str, str]:
        """Fail unless the daemon runs Linux containers, enforces limits and has the image."""
        code, out, err = await self._cli("info", "--format", "{{json .}}")
        try:
            info = json.loads(out)
        except json.JSONDecodeError:
            info = {}
        if code != 0 or not info.get("ServerVersion"):
            raise SandboxUnavailable(f"Docker daemon not reachable: {err.strip()[:300]}")
        if info.get("OSType") != "linux":
            raise SandboxUnavailable("Docker must be running Linux containers")
        missing = [k for k in ("MemoryLimit", "SwapLimit", "CpuCfsQuota", "PidsLimit")
                   if not info.get(k)]  # fmt: skip
        if missing:
            raise SandboxUnavailable(f"daemon cannot enforce limits: {', '.join(missing)}")
        code, out, err = await self._cli("image", "inspect", "--format", "{{.Id}}", self.image)
        if code != 0:
            raise SandboxUnavailable(
                f"image {self.image!r} not found; build it with "
                f"'docker build -f docker/Dockerfile -t {DEFAULT_IMAGE} .'"
            )
        return {"server_version": str(info["ServerVersion"]), "image_id": out.strip()}

    async def run(self, command: Sequence[str], stdin: bytes = b"") -> ExecResult:
        """Run one command in a new container and always remove it."""
        async with self._slots:
            facts = await self.check()
            run_id = new_id()
            log = EventLog(self.trace) if self.trace else None
            if log:
                config = self.limits.model_dump()
                config["cpus"] = str(config["cpus"])
                config["wall_seconds"] = str(config["wall_seconds"])
                log.record(
                    EventKind.SANDBOX_STARTED,
                    run_id,
                    "-",
                    image=self.image,
                    flags=" ".join(container_flags(self.limits)),
                    stdin_bytes=len(stdin),
                    **facts,
                    **config,
                )
            started = time.perf_counter_ns()
            outcome, exit_code, removed = Outcome.ERROR, None, False
            oom_flag, oom_kills = False, None
            name = f"faultline-{run_id}"
            try:
                try:
                    (
                        outcome,
                        exit_code,
                        stdout,
                        stderr,
                        oom_flag,
                        oom_kills,
                    ) = await self._execute(run_id, name, command, stdin)
                finally:
                    removed = await finish(self._remove(name))
            except asyncio.CancelledError:
                outcome = Outcome.CANCELLED
                raise
            finally:
                if log:
                    log.record(
                        EventKind.SANDBOX_FINISHED,
                        run_id,
                        "-",
                        outcome=outcome,
                        exit_code=exit_code,
                        removed=removed,
                        docker_oom_flag=oom_flag,
                        oom_kills=oom_kills,
                        duration_ns=time.perf_counter_ns() - started,
                    )
                    await finish(asyncio.to_thread(log.close))
            if not removed:
                raise SandboxError(f"container {name} could not be removed")
            return ExecResult(
                run_id=run_id,
                outcome=outcome,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                duration_ns=time.perf_counter_ns() - started,
                dropped_events=log.dropped if log else 0,
                docker_oom_flag=oom_flag,
                oom_kills=oom_kills,
            )

    async def _remove(self, name: str) -> bool:
        code, _, err = await self._cli("rm", "--force", "--volumes", name)
        return code == 0 or "No such container" in err

    async def _execute(
        self, run_id: str, name: str, command: Sequence[str], stdin: bytes
    ) -> tuple[Outcome, int, bytes, str, bool, int | None]:
        nonce = run_id
        # Finish `create` even if cancelled, so that removal cannot race with creation.
        code, _, err = await finish(
            self._cli(
                "create",
                "--interactive",
                f"--name={name}",
                f"--label={LABEL}=1",
                *container_flags(self.limits),
                self.image,
                "python",
                "-I",
                "-S",
                "-c",
                _GUARD_SOURCE,
                nonce,
                *command,
            )
        )
        if code != 0:
            raise SandboxError(f"docker create failed: {err.strip()[:500]}")
        client = await asyncio.create_subprocess_exec(
            self.docker,
            "start",
            "--attach",
            "--interactive",
            name,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        output, errors = bytearray(), bytearray()
        overflow = asyncio.Event()

        async def feed() -> None:
            assert client.stdin
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                client.stdin.write(stdin)  # the command may exit without reading it
                await client.stdin.drain()
            client.stdin.close()

        async def collect() -> None:
            assert client.stdout
            while chunk := await client.stdout.read(65536):
                output.extend(chunk[: self.limits.output_bytes + 1 - len(output)])
                if len(output) > self.limits.output_bytes:
                    overflow.set()

        async def collect_errors() -> None:
            assert client.stderr
            while chunk := await client.stderr.read(4096):
                errors.extend(chunk)
                del errors[:-_STDERR_KEEP]

        io = asyncio.gather(feed(), collect(), collect_errors(), client.wait())
        watcher = asyncio.ensure_future(overflow.wait())
        waiting: set[asyncio.Future[Any]] = {io, watcher}
        timed_out = False
        try:
            done, _ = await asyncio.wait(
                waiting,
                timeout=self.limits.wall_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            timed_out = not done
        finally:
            watcher.cancel()
            if not io.done():  # killing the client alone would leave the container running
                await finish(self._cli("kill", name))
                if client.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        client.kill()
            await finish(asyncio.wait_for(io, _CLI_TIMEOUT))

        code, out, err = await self._cli("inspect", "--format", "{{json .State}}", name)
        if code != 0:
            raise SandboxError(f"docker inspect failed: {err.strip()[:500]}")
        state = json.loads(out)
        if state.get("Error"):
            raise SandboxError(f"container did not start: {state['Error'][:500]}")
        exit_code = int(state["ExitCode"])
        report_free, oom_kills = split_report(bytes(errors), nonce)
        oom_flag = bool(state["OOMKilled"])
        outcome = classify(
            output_overflow=overflow.is_set(),
            timed_out=timed_out,
            oom_flag=oom_flag,
            oom_kills=oom_kills,
            exit_code=exit_code,
        )
        text = report_free.decode(errors="replace")
        return outcome, exit_code, bytes(output), text, oom_flag, oom_kills

    async def remove_orphans(self) -> int:
        """Remove containers left by a dead parent. Do not call while runs are active."""
        code, out, err = await self._cli("ps", "--all", "--quiet", f"--filter=label={LABEL}=1")
        if code != 0:
            raise SandboxUnavailable(err.strip()[:300])
        ids = out.split()
        for container in ids:
            if not await self._remove(container):
                raise SandboxError(f"could not remove {container}")
        return len(ids)
