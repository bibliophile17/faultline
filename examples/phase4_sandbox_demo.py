"""Run a crashing operation inside a sandbox. Needs Docker and the sandbox image."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from faultline.core.models import BumpVersion, ProjectState
from faultline.environment.store import Environment
from faultline.faults.process import Point, ProcessFault
from faultline.sandbox.docker import DockerSandbox, SandboxUnavailable
from faultline.sandbox.entry import Step
from faultline.sandbox.runner import run_operations
from faultline.sandbox.snapshot import Snapshot
from faultline.verification.snapshot import read_snapshot


async def main() -> None:
    with TemporaryDirectory() as directory:
        env = Environment.create(Path(directory) / "env.db", {"app": ProjectState(version=1)})
        step = Step(
            operation_id="bump",
            operation=BumpVersion(project="app"),
            fault=ProcessFault(point=Point.AFTER_COMMIT),
        )
        try:
            run = await run_operations(DockerSandbox(), Snapshot.capture(env.path), [step])
        except SandboxUnavailable as error:
            raise SystemExit(f"sandbox unavailable, nothing was run: {error}") from None
        print(f"sandbox: {run.execution.outcome}")
        if run.snapshot:
            after = read_snapshot(run.snapshot.restore(Path(directory) / "after.db"))
            before = read_snapshot(env.path)
            print(f"host version {before.projects['app'].version}, "
                  f"sandbox result version {after.projects['app'].version}")  # fmt: skip


if __name__ == "__main__":
    asyncio.run(main())
