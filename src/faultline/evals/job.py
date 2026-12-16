"""Entry point of one evaluation process: `python -m faultline.evals.job <job.json>`.

Reads the job, runs it inside the job's own directory and writes `measure.json`, then
`outcome.json`. The outcome is written last and atomically, so its presence means the run
finished. A crash, kill or hang leaves no outcome, and the engine records that as such.

The probe kinds exist to test the engine's handling of misbehaving evaluations.
"""

import os
import sys
import time
from pathlib import Path

from faultline.agents.harness import run_multi
from faultline.core.models import Claim, Outcome
from faultline.evals.measure import Measurement
from faultline.evals.outcome import (
    EvalOutcome,
    JobStatus,
    multi_outcome,
    single_outcome,
)
from faultline.evals.runner import run_scenario
from faultline.evals.trials import EvalJob
from faultline.tracing.events import EventKind

OUTCOME_FILE = "outcome.json"
MEASURE_FILE = "measure.json"


def _atomic(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _fields(job: EvalJob) -> dict[str, object]:
    task = (job.single or job.multi).task_id if (job.single or job.multi) else "probe"  # type: ignore[union-attr]
    return {
        "kind": job.kind,
        "group": job.group,
        "scenario_id": job.scenario_id,
        "task_id": task,
        "trial": job.trial,
        "seed": job.seed,
        "key": job.key,
    }


def _probe(job: EvalJob) -> EvalOutcome:
    behaviour = job.probe or ""
    if behaviour == "crash":
        os._exit(3)  # no cleanup, as a hard crash
    if behaviour == "hang":
        while True:
            time.sleep(60)
    if behaviour == "garbage":
        _atomic(Path(OUTCOME_FILE), "{not json")
        raise SystemExit(0)
    if behaviour.startswith("sleep:"):
        time.sleep(float(behaviour.split(":", 1)[1]))
    return EvalOutcome(
        **_fields(job),  # type: ignore[arg-type]
        evaluation_id=f"probe-{job.key}",
        status=JobStatus.COMPLETED,
        claim=Claim.SUCCESS,
        verdict=Outcome.PASS,
        category="completed",
        success=True,
    )


def run_job(job: EvalJob, directory: Path) -> tuple[EvalOutcome, Measurement]:
    started = time.process_time()
    tokens: int | None = None
    launches: int | None = None
    if job.single is not None:
        record = run_scenario(job.single, directory)
        outcome = single_outcome(_fields(job), record)
        tokens = record.result.peak_tokens * max(1, record.result.executions)
        launches = sum(e.kind is EventKind.WORKER_EXITED for e in record.trace)
    elif job.multi is not None:
        multi = run_multi(job.multi, directory)
        outcome = multi_outcome(_fields(job), multi)
        tokens = multi.result.estimated_token_units
        launches = sum(e.kind is EventKind.WORKER_EXITED for e in multi.trace)
    else:
        os.chdir(directory)  # probe files stay inside the job's directory
        outcome = _probe(job)
    measurement = Measurement(
        key=job.key,
        status=JobStatus.COMPLETED,
        cpu_seconds=time.process_time() - started,
        estimated_token_units=tokens,
        worker_launches=launches,
    )
    return outcome, measurement


def main(argv: list[str]) -> int:
    job_path = Path(argv[1]).resolve()
    job = EvalJob.model_validate_json(job_path.read_text(encoding="utf-8"), strict=False)
    directory = job_path.parent
    outcome, measurement = run_job(job, directory)
    _atomic(directory / MEASURE_FILE, measurement.model_dump_json(indent=2) + "\n")
    _atomic(directory / OUTCOME_FILE, outcome.model_dump_json(indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
