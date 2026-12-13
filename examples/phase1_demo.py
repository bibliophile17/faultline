"""A caller that sends one logical release twice and claims success.

No fault is injected here; timeout injection arrives in Phase 3.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from faultline.core.models import (
    AgentReport,
    AppendChangelog,
    BumpVersion,
    Claim,
    Episode,
    IntendedOperation,
    ProjectState,
    TaskSpec,
    ToolRequest,
)
from faultline.environment.store import Environment
from faultline.evals.metrics import silent_failure_rate
from faultline.verification.snapshot import read_snapshot
from faultline.verification.verifier import verify

SPEC = TaskSpec(
    task_id="release-1",
    initial={"app": ProjectState(version=1, changelog=("Initial release",))},
    intended=(
        IntendedOperation(
            operation_id="release-1:log",
            operation=AppendChangelog(project="app", entry="Fix login bug"),
        ),
        IntendedOperation(operation_id="release-1:bump", operation=BumpVersion(project="app")),
    ),
)


def run(sends: int) -> Episode:
    with TemporaryDirectory() as directory:
        env = Environment.create(Path(directory) / "env.db", SPEC.initial)
        for _ in range(sends):
            for item in SPEC.intended:
                env.execute(ToolRequest(operation_id=item.operation_id, operation=item.operation))
        report = AgentReport(claim=Claim.SUCCESS, detail="release done")
        return Episode(report=report, verdict=verify(SPEC, read_snapshot(env.path)))


def main() -> None:
    episodes = [run(1), run(2)]
    for label, episode in zip(("sent once", "sent twice"), episodes, strict=True):
        print(
            f"{label}: agent claims {episode.report.claim}, verifier says {episode.verdict.outcome}"
        )
        for finding in episode.verdict.findings:
            print(f"  - {finding.violation}: {finding.subject}: {finding.message}")
    rate = silent_failure_rate(episodes)
    print(f"SFR = {rate.false_claims}/{rate.success_claims}")


if __name__ == "__main__":
    main()
