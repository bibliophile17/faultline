"""Latency and resource measurements. Kept apart from every deterministic artifact.

These numbers differ from run to run and between machines. They are written to their own
files (`measure.json` per job, `timing.json` per batch), are not part of `EvalOutcome`,
`EvalRecord` or any digest, and are compared only with statistical tests that say so.

Units, plainly:
* `wall_seconds`: elapsed time from process start to exit, measured by the parent.
* `cpu_seconds`: CPU time of the evaluation process itself. It excludes the worker
  processes it launches, so it understates total CPU.
* `estimated_token_units`: bytes/4 of the text an agent would have been given. It is an
  estimate from a byte count, not a tokenizer. It is not money, and nothing here prices it.
"""

from faultline.core.models import Model
from faultline.evals.outcome import JobStatus


class Measurement(Model):
    key: str
    status: JobStatus
    wall_seconds: float | None = None
    cpu_seconds: float | None = None
    estimated_token_units: int | None = None  # deterministic given the inputs
    worker_launches: int | None = None  # deterministic given the inputs


class BatchTiming(Model):
    wall_seconds: float
    max_concurrency: int  # most evaluations observed running at once
    concurrency_limit: int
    measurements: tuple[Measurement, ...]
