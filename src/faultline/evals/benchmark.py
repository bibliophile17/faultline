"""Per-group benchmark summaries with their sample sizes and stated assumptions.

Definitions
-----------
* A *trial* is one evaluation job. A *success* is a trial the verifier passed and whose
  agent also claimed success truthfully (category `completed`).
* Trials that did not finish (timeout, crash, cancel, invalid output) count as failures in
  the success rate and are reported separately. They are excluded from the false-success
  rate, because they made no claim.
* pass@k is computed per task (one scenario, its trials) with the unbiased estimator of
  `stats.pass_at_k`, then averaged over the tasks for which k <= n. Trials here differ by a
  seeded fault schedule, so pass@k measures robustness across fault schedules. It is not
  the sampling-variance pass@k reported for language models, because these agents are
  deterministic: repeating one scenario gives the same result every time.
* Groups are never pooled.
"""

import json
import statistics
from collections.abc import Sequence
from pathlib import Path

from faultline.core.models import Claim, Model
from faultline.evals.measure import Measurement
from faultline.evals.outcome import EvalOutcome, JobStatus
from faultline.evals.parallel import BatchRun
from faultline.evals.stats import (
    DEFAULT_CONFIDENCE,
    MIN_SAMPLES,
    Interval,
    bootstrap_interval,
    pass_at_k,
    percentile,
    wilson_interval,
)

DEFAULT_KS = (1, 3, 5)


class Summary(Model):
    """Location and spread of a measured quantity. The interval is for the median."""

    n: int
    mean: float
    median: float
    p95: float
    median_interval: Interval | None  # None below the minimum sample size


class TaskPass(Model):
    scenario_id: str
    trials: int
    successes: int
    pass_at: dict[int, float | None]  # None where k > trials


class GroupBench(Model):
    group: str
    trials: int
    finished: int
    infrastructure_failures: dict[str, int]
    successes: int
    environment_passes: int  # verifier PASS, whatever the agent claimed
    success_claims: int
    false_success: int
    duplicate_runs: int
    redundant_effects: int
    mean_retries: float | None
    success_rate: float | None
    success_interval: Interval | None
    false_success_rate: float | None  # undefined without success claims
    false_success_interval: Interval | None
    pass_at_k: dict[int, float | None]  # mean over tasks where defined
    pass_at_k_tasks: dict[int, int]  # how many tasks that mean covers
    tasks: tuple[TaskPass, ...]
    latency_seconds: Summary | None  # wall time of finished trials
    token_units: Summary | None  # estimated token units; not money
    cpu_seconds: Summary | None


class GroupSamples(Model):
    wall_seconds: tuple[float, ...] = ()
    token_units: tuple[float, ...] = ()


class BenchSummary(Model):
    digest: str  # of the deterministic outcomes
    min_samples: int
    confidence: float
    groups: tuple[GroupBench, ...]
    outcomes: tuple[EvalOutcome, ...]
    samples: dict[str, GroupSamples]  # raw measurements per group, for later comparisons

    def group(self, name: str) -> GroupBench | None:
        return next((g for g in self.groups if g.group == name), None)


def _summary(values: Sequence[float], min_samples: int, seed: int) -> Summary | None:
    if not values:
        return None
    return Summary(
        n=len(values),
        mean=statistics.fmean(values),
        median=statistics.median(values),
        p95=percentile(values, 95),
        median_interval=bootstrap_interval(
            values, statistic="median", seed=seed, min_samples=min_samples
        ),
    )


def _group(
    name: str,
    outcomes: Sequence[EvalOutcome],
    measurements: dict[str, Measurement],
    ks: Sequence[int],
    confidence: float,
    min_samples: int,
    seed: int,
) -> tuple[GroupBench, GroupSamples]:
    finished = [o for o in outcomes if o.status is JobStatus.COMPLETED]
    failures: dict[str, int] = {}
    for o in outcomes:
        if o.status is not JobStatus.COMPLETED:
            failures[o.status.value] = failures.get(o.status.value, 0) + 1
    claims = [o for o in finished if o.claim is Claim.SUCCESS]
    by_task: dict[str, list[EvalOutcome]] = {}
    for o in outcomes:
        by_task.setdefault(o.scenario_id, []).append(o)
    tasks = tuple(
        TaskPass(
            scenario_id=sid,
            trials=len(items),
            successes=sum(i.success for i in items),
            pass_at={
                k: pass_at_k(len(items), sum(i.success for i in items), k)
                if k <= len(items)
                else None
                for k in ks
            },
        )
        for sid, items in sorted(by_task.items())
    )
    pass_means: dict[int, float | None] = {}
    pass_counts: dict[int, int] = {}
    for k in ks:
        defined = [t.pass_at[k] for t in tasks if t.pass_at[k] is not None]
        pass_counts[k] = len(defined)
        pass_means[k] = statistics.fmean(defined) if defined else None  # type: ignore[arg-type]
    successes = sum(o.success for o in outcomes)
    false_success = sum(o.false_success for o in claims)
    walls = [
        m.wall_seconds
        for o in finished
        if (m := measurements.get(o.key)) is not None and m.wall_seconds is not None
    ]
    tokens = [
        float(m.estimated_token_units)
        for o in finished
        if (m := measurements.get(o.key)) is not None and m.estimated_token_units is not None
    ]
    cpu = [
        m.cpu_seconds
        for o in finished
        if (m := measurements.get(o.key)) is not None and m.cpu_seconds is not None
    ]
    bench = GroupBench(
        group=name,
        trials=len(outcomes),
        finished=len(finished),
        infrastructure_failures=dict(sorted(failures.items())),
        successes=successes,
        environment_passes=sum(o.completed_in_environment for o in finished),
        success_claims=len(claims),
        false_success=false_success,
        duplicate_runs=sum(o.redundant_effects > 0 for o in finished),
        redundant_effects=sum(o.redundant_effects for o in finished),
        mean_retries=statistics.fmean(o.retries_used for o in finished) if finished else None,
        success_rate=successes / len(outcomes) if outcomes else None,
        success_interval=wilson_interval(successes, len(outcomes), confidence),
        false_success_rate=false_success / len(claims) if claims else None,
        false_success_interval=wilson_interval(false_success, len(claims), confidence),
        pass_at_k=pass_means,
        pass_at_k_tasks=pass_counts,
        tasks=tasks,
        latency_seconds=_summary(walls, min_samples, seed),
        token_units=_summary(tokens, min_samples, seed),
        cpu_seconds=_summary(cpu, min_samples, seed),
    )
    return bench, GroupSamples(
        wall_seconds=tuple(walls),
        token_units=tuple(tokens),
    )


def summarize(
    run: BatchRun,
    ks: Sequence[int] = DEFAULT_KS,
    confidence: float = DEFAULT_CONFIDENCE,
    min_samples: int = MIN_SAMPLES,
    seed: int = 0,
) -> BenchSummary:
    """Group the outcomes of one batch and attach measurements. Never pools groups."""
    measurements = {m.key: m for m in run.timing.measurements}
    groups: dict[str, list[EvalOutcome]] = {}
    for o in run.outcomes:
        groups.setdefault(o.group, []).append(o)
    built = {
        name: _group(name, items, measurements, ks, confidence, min_samples, seed)
        for name, items in sorted(groups.items())
    }
    return BenchSummary(
        digest=run.digest,
        min_samples=min_samples,
        confidence=confidence,
        groups=tuple(b for b, _ in built.values()),
        outcomes=run.outcomes,
        samples={name: s for name, (_, s) in built.items()},
    )


def save_baseline(summary: BenchSummary, path: Path) -> None:
    path.write_text(
        json.dumps(json.loads(summary.model_dump_json()), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def load_baseline(path: Path) -> BenchSummary:
    return BenchSummary.model_validate_json(path.read_text(encoding="utf-8"), strict=False)
