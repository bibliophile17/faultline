"""Crash a real worker at each point and show how recovery decides."""

from pathlib import Path
from tempfile import TemporaryDirectory

from faultline.core.models import BumpVersion, ProjectState
from faultline.environment.store import Environment
from faultline.faults.process import Point, ProcessFault
from faultline.runtime.supervisor import Supervisor
from faultline.verification.snapshot import read_snapshot


def main() -> None:
    for point in Point:
        with TemporaryDirectory() as directory:
            env = Environment.create(Path(directory) / "env.db", {"app": ProjectState(version=1)})
            result = Supervisor(env.path).run(
                "bump", BumpVersion(project="app"), [ProcessFault(point=point)]
            )
            version = read_snapshot(env.path).projects["app"].version
            print(
                f"crash {point:<14} workers={len(result.workers)} "
                f"state={result.state} version={version}"
            )


if __name__ == "__main__":
    main()
