"""Run several operations through a bounded pool, one of them crashing."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from faultline.core.models import BumpVersion, ProjectState
from faultline.environment.store import Environment
from faultline.faults.process import Point, ProcessFault
from faultline.runtime.pool import WorkerPool


async def main() -> None:
    with TemporaryDirectory() as directory:
        names = [f"p{i}" for i in range(4)]
        env = Environment.create(
            Path(directory) / "env.db", {n: ProjectState(version=0) for n in names}
        )
        async with WorkerPool(env.path, concurrency=2, queue_size=2) as pool:
            jobs = [
                await pool.submit(
                    f"bump-{name}",
                    BumpVersion(project=name),
                    [ProcessFault(point=Point.AFTER_RECEIVE)] if name == "p1" else [],
                )
                for name in names
            ]
            for job in jobs:
                r = await job.result()
                print(
                    f"{r.operation_id}: {r.state} attempts={r.attempts} "
                    f"run={r.run_ns / 1e6:.0f}ms cpu={r.worker_cpu_ns / 1e6:.0f}ms "
                    f"unmeasured={r.unmeasured_workers}"
                )
        print(f"peak workers: {pool.peak_workers}")


if __name__ == "__main__":
    asyncio.run(main())
