"""Gates and baseline comparison.

Gate statuses are three-valued. PASS needs evidence that the sample is large enough and the
measurement is inside the threshold. FAIL needs evidence that it is outside, or a measured
count that breaks a hard limit. Anything the sample cannot decide is INCONCLUSIVE, and
INCONCLUSIVE never counts as a pass: `overall_status` is FAIL if any gate fails, otherwise
INCONCLUSIVE if any gate is inconclusive, and PASS only when every gate passed.

Rules
-----
* Absolute rate gates compare a Wilson interval with the threshold. Below `min_samples`
  trials they are INCONCLUSIVE.
* Median gates use a seeded bootstrap interval, and need `min_samples` measurements.
* Hard count gates (duplicate runs, mean retries, infrastructure failures) FAIL on any
  observed breach, since a measured count is a fact about the trials run. They PASS only
  with at least `min_samples` trials, because a clean result from few trials says little.
* Baseline comparisons run Fisher exact tests (proportions) and permutation tests (medians)
  as one family, Holm-adjusted at `alpha`; see `stats`. A relative gate fails only when the
  adjusted test shows a significant change in the bad direction *and* the ratio exceeds
  its limit.
* Job-level comparison is exact: the same evaluation ID (same inputs) with a different
  outcome is reported as a fact, without a p-value, because these runs are deterministic.
"""

from collections.abc import Iterable
from enum import StrEnum

from faultline.core.models import Model
from faultline.evals.benchmark import BenchSummary, GroupBench, Summary
from faultline.evals.stats import (
    DEFAULT_ALPHA,
    DEFAULT_CONFIDENCE,
    MIN_SAMPLES,
    Evidence,
    Interval,
    TestResult,
    correct_family,
    mean_test,
    proportion_test,
)


class GateStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


class GateConfig(Model):
    alpha: float = DEFAULT_ALPHA
    confidence: float = DEFAULT_CONFIDENCE
    min_samples: int = MIN_SAMPLES
    min_success_rate: float | None = None
    max_false_success_rate: float | None = None
    max_duplicate_runs: int | None = None
    max_mean_retries: float | None = None
    max_infrastructure_failures: int = 0
    max_median_latency_seconds: float | None = None
    max_median_token_units: float | None = None
    max_latency_ratio: float | None = None  # candidate median / baseline median
    max_token_ratio: float | None = None
    fail_on_correctness_regression: bool = True
    seed: int = 0


class GateResult(Model):
    group: str
    gate: str
    status: GateStatus
    observed: str
    threshold: str
    reason: str


def _gate(
    group: str, gate: str, status: GateStatus, observed: str, threshold: str, reason: str
) -> GateResult:
    return GateResult(
        group=group, gate=gate, status=status, observed=observed, threshold=threshold, reason=reason
    )


def _fmt(interval: Interval | None) -> str:
    return "n/a" if interval is None else f"[{interval.low:.3f}, {interval.high:.3f}]"


def _rate_gate(
    group: str,
    name: str,
    count: int,
    n: int,
    interval: Interval | None,
    threshold: float,
    *,
    upper_limit: bool,
    min_samples: int,
) -> GateResult:
    observed = f"{count}/{n}, {_fmt(interval)}" if n else "no samples"
    limit = f"{'<=' if upper_limit else '>='} {threshold}"
    if n < min_samples or interval is None:
        return _gate(
            group, name, GateStatus.INCONCLUSIVE, observed, limit, f"n={n} < {min_samples}"
        )
    if upper_limit:
        ok, bad = interval.high <= threshold, interval.low > threshold
    else:
        ok, bad = interval.low >= threshold, interval.high < threshold
    if bad:
        return _gate(
            group, name, GateStatus.FAIL, observed, limit, "interval entirely beyond the limit"
        )
    if ok:
        return _gate(
            group, name, GateStatus.PASS, observed, limit, "interval entirely within the limit"
        )
    return _gate(
        group, name, GateStatus.INCONCLUSIVE, observed, limit, "interval straddles the limit"
    )


def _median_gate(
    group: str, name: str, summary: Summary | None, threshold: float, min_samples: int
) -> GateResult:
    limit = f"median <= {threshold}"
    if summary is None or summary.median_interval is None:
        n = 0 if summary is None else summary.n
        return _gate(
            group,
            name,
            GateStatus.INCONCLUSIVE,
            f"n={n}",
            limit,
            f"fewer than {min_samples} measurements",
        )
    interval = summary.median_interval
    observed = f"median {summary.median:.4g}, {_fmt(interval)}, n={summary.n}"
    if interval.low > threshold:
        return _gate(
            group, name, GateStatus.FAIL, observed, limit, "interval entirely above the limit"
        )
    if interval.high <= threshold:
        return _gate(
            group, name, GateStatus.PASS, observed, limit, "interval entirely within the limit"
        )
    return _gate(
        group, name, GateStatus.INCONCLUSIVE, observed, limit, "interval straddles the limit"
    )


def _count_gate(
    group: str, name: str, observed: float, limit: float, trials: int, min_samples: int
) -> GateResult:
    text, bound = f"{observed:g} in {trials} trials", f"<= {limit:g}"
    if observed > limit:
        return _gate(group, name, GateStatus.FAIL, text, bound, "measured count exceeds the limit")
    if trials < min_samples:
        return _gate(group, name, GateStatus.INCONCLUSIVE, text, bound, f"only {trials} trials")
    return _gate(group, name, GateStatus.PASS, text, bound, "within the limit on the trials run")


def evaluate_gates(summary: BenchSummary, config: GateConfig) -> tuple[GateResult, ...]:
    """Absolute gates, per group."""
    out: list[GateResult] = []
    m = config.min_samples
    for g in summary.groups:
        failures = sum(g.infrastructure_failures.values())
        out.append(
            _count_gate(
                g.group,
                "infrastructure_failures",
                failures,
                config.max_infrastructure_failures,
                g.trials,
                m,
            )
        )
        if config.min_success_rate is not None:
            out.append(
                _rate_gate(
                    g.group,
                    "success_rate",
                    g.successes,
                    g.trials,
                    g.success_interval,
                    config.min_success_rate,
                    upper_limit=False,
                    min_samples=m,
                )
            )
        if config.max_false_success_rate is not None:
            gate = _rate_gate(
                g.group,
                "false_success_rate",
                g.false_success,
                g.success_claims,
                g.false_success_interval,
                config.max_false_success_rate,
                upper_limit=True,
                min_samples=m,
            )
            if g.success_claims == 0:
                gate = gate.model_copy(
                    update={"reason": "no success claims: the rate is undefined"}
                )
            out.append(gate)
        if config.max_duplicate_runs is not None:
            out.append(
                _count_gate(
                    g.group,
                    "duplicate_runs",
                    g.duplicate_runs,
                    config.max_duplicate_runs,
                    g.finished,
                    m,
                )
            )
        if config.max_mean_retries is not None:
            observed = g.mean_retries if g.mean_retries is not None else 0.0
            out.append(
                _count_gate(
                    g.group, "mean_retries", observed, config.max_mean_retries, g.finished, m
                )
            )
        if config.max_median_latency_seconds is not None:
            out.append(
                _median_gate(
                    g.group,
                    "median_latency",
                    g.latency_seconds,
                    config.max_median_latency_seconds,
                    m,
                )
            )
        if config.max_median_token_units is not None:
            out.append(
                _median_gate(
                    g.group, "median_token_units", g.token_units, config.max_median_token_units, m
                )
            )
    return tuple(out)


class Finding(Model):
    group: str
    metric: str
    worse_when: str  # "higher" or "lower"
    test: TestResult
    verdict: str  # regression, improvement, no_detectable_difference, inconclusive


class JobChange(Model):
    key: str
    group: str
    before: str
    after: str


class Comparison(Model):
    baseline_digest: str
    candidate_digest: str
    identical_outcomes: bool
    findings: tuple[Finding, ...]
    job_changes: tuple[JobChange, ...]  # exact differences between runs of identical inputs
    unmatched_jobs: int  # jobs with no baseline counterpart of the same inputs
    gates: tuple[GateResult, ...]
    alpha: float
    family_size: int  # number of tests that were Holm-adjusted together


def _label(o_status: str, category: str | None) -> str:
    return category or o_status


def _tests(
    g0: GroupBench, g1: GroupBench, a: BenchSummary, b: BenchSummary, cfg: GateConfig
) -> list[tuple[str, str, TestResult]]:
    name = g0.group
    m, alpha = cfg.min_samples, cfg.alpha
    tests = [
        (
            "success_rate",
            "lower",
            proportion_test(
                f"{name}/success_rate",
                g0.successes,
                g0.trials,
                g1.successes,
                g1.trials,
                min_samples=m,
                alpha=alpha,
            ),
        ),
        (
            "false_success_rate",
            "higher",
            proportion_test(
                f"{name}/false_success_rate",
                g0.false_success,
                g0.success_claims,
                g1.false_success,
                g1.success_claims,
                min_samples=m,
                alpha=alpha,
            ),
        ),
        (
            "duplicate_rate",
            "higher",
            proportion_test(
                f"{name}/duplicate_rate",
                g0.duplicate_runs,
                g0.finished,
                g1.duplicate_runs,
                g1.finished,
                min_samples=m,
                alpha=alpha,
            ),
        ),
    ]
    sa, sb = a.samples.get(name), b.samples.get(name)
    if sa is not None and sb is not None:
        tests.append(
            (
                "latency",
                "higher",
                mean_test(
                    f"{name}/latency",
                    sa.wall_seconds,
                    sb.wall_seconds,
                    statistic="median",
                    min_samples=m,
                    alpha=alpha,
                    seed=cfg.seed,
                ),
            )
        )
        tests.append(
            (
                "token_units",
                "higher",
                mean_test(
                    f"{name}/token_units",
                    sa.token_units,
                    sb.token_units,
                    statistic="median",
                    min_samples=m,
                    alpha=alpha,
                    seed=cfg.seed,
                ),
            )
        )
    return tests


def _verdict(test: TestResult, worse_when: str) -> str:
    if test.evidence is Evidence.INCONCLUSIVE:
        return "inconclusive"
    if test.evidence is Evidence.NO_DETECTABLE_DIFFERENCE:
        return "no_detectable_difference"
    return "regression" if test.direction == worse_when else "improvement"


def _ratio(g0: GroupBench, g1: GroupBench, metric: str) -> float | None:
    s0, s1 = (
        (g0.latency_seconds, g1.latency_seconds)
        if metric == "latency"
        else (g0.token_units, g1.token_units)
    )
    if s0 is None or s1 is None or s0.median == 0:
        return None
    return s1.median / s0.median


def compare_summaries(
    baseline: BenchSummary, candidate: BenchSummary, config: GateConfig
) -> Comparison:
    """Judge a candidate run against a baseline, group by group."""
    pending: list[tuple[str, str, str, TestResult]] = []
    pairs: dict[str, tuple[GroupBench, GroupBench]] = {}
    for g1 in candidate.groups:
        g0 = baseline.group(g1.group)
        if g0 is None:
            continue
        pairs[g1.group] = (g0, g1)
        pending += [
            (g1.group, metric, worse, t)
            for metric, worse, t in _tests(g0, g1, baseline, candidate, config)
        ]
    corrected = correct_family([t for *_, t in pending], config.alpha)
    findings = tuple(
        Finding(
            group=grp, metric=metric, worse_when=worse, test=test, verdict=_verdict(test, worse)
        )
        for (grp, metric, worse, _), test in zip(pending, corrected, strict=True)
    )
    before = {o.key: o for o in baseline.outcomes}
    changes: list[JobChange] = []
    unmatched = 0
    for o in candidate.outcomes:
        old = before.get(o.key)
        if old is None or old.evaluation_id != o.evaluation_id or not old.evaluation_id:
            unmatched += 1
            continue
        if (old.status, old.category, old.verdict) != (o.status, o.category, o.verdict):
            changes.append(
                JobChange(
                    key=o.key,
                    group=o.group,
                    before=_label(old.status, old.category),
                    after=_label(o.status, o.category),
                )
            )
    gates: list[GateResult] = []
    for group, (g0, g1) in pairs.items():
        mine = [f for f in findings if f.group == group]
        correctness = [
            f for f in mine if f.metric in ("success_rate", "false_success_rate", "duplicate_rate")
        ]
        if config.fail_on_correctness_regression:
            regressed = [f.metric for f in correctness if f.verdict == "regression"]
            unsure = [f.metric for f in correctness if f.verdict == "inconclusive"]
            if regressed:
                gates.append(
                    _gate(
                        group,
                        "correctness_regression",
                        GateStatus.FAIL,
                        ", ".join(regressed),
                        "no significant regression",
                        "significant change in the bad direction",
                    )
                )
            elif unsure:
                gates.append(
                    _gate(
                        group,
                        "correctness_regression",
                        GateStatus.INCONCLUSIVE,
                        ", ".join(unsure),
                        "no significant regression",
                        "sample too small to test",
                    )
                )
            else:
                gates.append(
                    _gate(
                        group,
                        "correctness_regression",
                        GateStatus.PASS,
                        "none detected",
                        "no significant regression",
                        "adequate sample, no significant regression (not proof of equivalence)",
                    )
                )
        for metric, limit in (
            ("latency", config.max_latency_ratio),
            ("token_units", config.max_token_ratio),
        ):
            if limit is None:
                continue
            f = next((x for x in mine if x.metric == metric), None)
            ratio = _ratio(g0, g1, "latency" if metric == "latency" else "tokens")
            text = "n/a" if ratio is None else f"x{ratio:.3f}"
            if f is None or f.verdict == "inconclusive" or ratio is None:
                gates.append(
                    _gate(
                        group,
                        f"{metric}_ratio",
                        GateStatus.INCONCLUSIVE,
                        text,
                        f"<= x{limit:g}",
                        f.test.reason if f else "no measurements",
                    )
                )
            elif f.verdict == "regression" and ratio > limit:
                gates.append(
                    _gate(
                        group,
                        f"{metric}_ratio",
                        GateStatus.FAIL,
                        text,
                        f"<= x{limit:g}",
                        "significant increase beyond the limit",
                    )
                )
            else:
                gates.append(
                    _gate(
                        group,
                        f"{metric}_ratio",
                        GateStatus.PASS,
                        text,
                        f"<= x{limit:g}",
                        "no significant increase beyond the limit",
                    )
                )
        group_changes = [c for c in changes if c.group == group]
        lost = [c for c in group_changes if c.before == "completed" and c.after != "completed"]
        if lost:
            gates.append(
                _gate(
                    group,
                    "job_regressions",
                    GateStatus.FAIL,
                    f"{len(lost)} jobs",
                    "0 jobs",
                    "jobs that succeeded before now do not (exact comparison)",
                )
            )
        elif any(o.group == group and before.get(o.key) is not None for o in candidate.outcomes):
            gates.append(
                _gate(
                    group,
                    "job_regressions",
                    GateStatus.PASS,
                    "0 jobs",
                    "0 jobs",
                    "no previously successful job regressed (exact comparison)",
                )
            )
        else:
            gates.append(
                _gate(
                    group,
                    "job_regressions",
                    GateStatus.INCONCLUSIVE,
                    "no matching jobs",
                    "0 jobs",
                    "no job with identical inputs in the baseline",
                )
            )
    for g1 in candidate.groups:
        if g1.group not in pairs:
            gates.append(
                _gate(
                    g1.group,
                    "baseline_present",
                    GateStatus.INCONCLUSIVE,
                    "missing",
                    "present",
                    "no baseline for this group",
                )
            )
    return Comparison(
        baseline_digest=baseline.digest,
        candidate_digest=candidate.digest,
        identical_outcomes=baseline.digest == candidate.digest,
        findings=findings,
        job_changes=tuple(changes),
        unmatched_jobs=unmatched,
        gates=tuple(gates),
        alpha=config.alpha,
        family_size=sum(f.test.p_adjusted is not None for f in findings),
    )


def overall_status(results: Iterable[GateResult]) -> GateStatus:
    statuses = [r.status for r in results]
    if GateStatus.FAIL in statuses:
        return GateStatus.FAIL
    if not statuses or GateStatus.INCONCLUSIVE in statuses:
        return GateStatus.INCONCLUSIVE
    return GateStatus.PASS
